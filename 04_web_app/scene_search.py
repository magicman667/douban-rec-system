"""Intent-aware dual/tri-route scene search: semantic route + popular-pool route + concept-tag route.

Why: pure BGE nearest-neighbour over 140k movies returns many obscure titles because
short query <-> short movie-text similarity is flat (cos 0.50-0.60), Weaviate has no
douban_votes field, and intent words like 科幻/华语/高分/时间循环 were never enforced.
"""
import math
import re

GENRE_SYNONYMS = {
    '科幻': ['科幻', '太空', '外星', '赛博'], '喜剧': ['喜剧', '搞笑', '爆笑', '轻松', '欢乐'],
    '悬疑': ['悬疑', '推理', '侦探'], '爱情': ['爱情', '浪漫', '恋爱', '情侣', '甜宠'],
    '动作': ['动作', '打斗', '功夫'], '动画': ['动画', '动漫', '卡通'], '恐怖': ['恐怖', '吓人', '鬼片'],
    '惊悚': ['惊悚'], '犯罪': ['犯罪', '黑帮', '警匪'], '奇幻': ['奇幻', '魔幻', '魔法'], '战争': ['战争', '二战', '抗战'],
    '纪录片': ['纪录片'], '家庭': ['家庭片'], '历史': ['历史'], '传记': ['传记'], '音乐': ['音乐'], '武侠': ['武侠'],
    '冒险': ['冒险'],
}
REGION_SYNONYMS = [
    (['华语', '国产', '国语', '中国', '港片', '香港', '台湾', '内地'], ['中国大陆', '中国香港', '中国台湾', '香港', '台湾']),
    (['日本', '日系', '日影'], ['日本']), (['韩国', '韩影'], ['韩国']),
    (['美国', '好莱坞'], ['美国']), (['欧美', '西方'], ['美国', '英国', '法国', '德国']),
    (['英国', '英伦'], ['英国']), (['法国'], ['法国']), (['印度', '宝莱坞'], ['印度']),
]
QUALITY_WORDS = ['高分', '口碑', '佳作', '神作', '经典', '零差评', '好评', '必看', '高质量']
HOT_WORDS = ['热门', '大片', '爆款', '流行', '票房']
GENERIC = {'烧脑', '治愈', '催泪', '励志', '文艺', '友情', '亲情'}
SPECIFIC_W, GENERIC_W = 0.30, 0.08
CONCEPTS = {
    ('时间循环', '循环', '轮回', '无限循环'): ['轮回', '循环', '时间悖论', '时空'],
    ('穿越', '时空', '时间旅行'): ['穿越', '时空', '时间旅行', '时间悖论'],
    ('烧脑', '反转', '脑洞'): ['烧脑', '反转', '推理', '心理', '悬疑'],
    ('治愈', '温暖', '暖心', '温情'): ['治愈', '温情', '温暖', '感人', '暖心'],
    ('催泪', '感人', '哭'): ['感人', '催泪', '泪点'],
    ('励志', '热血'): ['励志', '热血', '成长'],
    ('青春', '校园'): ['青春', '校园', '初恋'],
    ('末日', '灾难'): ['灾难', '末日', '末世'],
    ('丧尸', '僵尸'): ['丧尸', '僵尸'],
    ('超级英雄', '漫威'): ['超级英雄', '漫威', 'DC', 'Marvel'],
    ('太空', '宇宙', '星际'): ['太空', '宇宙', '星际'],
    ('人工智能', '机器人', 'AI'): ['人工智能', '机器人', 'AI'],
    ('宫崎骏', '吉卜力'): ['宫崎骏', '吉卜力'],
    ('黑色幽默',): ['黑色幽默'],
    ('公路',): ['公路'],
    ('文艺',): ['文艺'],
    ('友情',): ['友情'],
    ('亲情',): ['亲情', '家庭'],
}
_TITLE_SUFFIX = re.compile(r'\s*-\s*电影$')


def clean_title(title):
    return _TITLE_SUFFIX.sub('', str(title or ''))


def parse_intent(q):
    genres = [g for g, ws in GENRE_SYNONYMS.items() if any(w in q for w in ws)]
    regions = sorted({v for ws, vals in REGION_SYNONYMS if any(w in q for w in ws) for v in vals})
    groups = [(ks, GENERIC_W if trig[0] in GENERIC else SPECIFIC_W) for trig, ks in CONCEPTS.items() if any(t in q for t in trig)]
    return {
        'genres': genres, 'regions': regions, 'groups': groups,
        'quality': any(w in q for w in QUALITY_WORDS), 'hot': any(w in q for w in HOT_WORDS),
    }


def smart_scene_search(repo, meta, query, avoid=True, top_k=10, pop_min_votes=10000):
    """Return list of movie dicts (public_dict + semantic_score + tags) ranked by intent-aware score."""
    from weaviate.classes.query import Filter, MetadataQuery

    q = query.strip()
    it = parse_intent(q)
    vec = repo.encoder(q)
    base = []
    if it['genres']:
        base.append(Filter.by_property('genres').contains_any(it['genres']))
    if it['regions']:
        base.append(Filter.by_property('regions').contains_any(it['regions']))
    if avoid:
        base.append(Filter.by_property('controversy_score').less_than(0.5))
    sampled = Filter.by_property('rating_count').greater_or_equal(30)

    def _all(parts):
        out = None
        for p in parts:
            out = p if out is None else (out & p)
        return out

    def _near(filters, limit):
        res = repo.collection.query.near_vector(
            near_vector=vec, target_vector='semantic', filters=filters, limit=limit,
            return_metadata=MetadataQuery(distance=True),
        )
        return res.objects

    pop_ids = [mid for mid, x in meta.items() if int(x.get('douban_votes') or 0) >= pop_min_votes]
    objs = list(_near(_all([sampled, *base]), 200))                       # Route A: semantic + intent
    if pop_ids:
        objs += _near(_all([Filter.by_property('movie_id').contains_any(pop_ids), *base]), 300)  # Route B: popular pool
    for ks, _w in it['groups']:                                             # Route C: concept tags
        kw = Filter.any_of([Filter.by_property('tags').like(f'*{k}*') for k in ks])
        objs += _near(_all([sampled, kw, *base]), 120)

    pool = {}
    for o in objs:
        props = o.properties
        mid = int(props['movie_id'])
        if mid in pool:
            continue
        ex = meta.get(mid, {})
        pool[mid] = {
            'obj': o, 'tags': str(props.get('tags') or ''),
            'sem': 1.0 - float(o.metadata.distance or 1.0),
            'votes': int(ex.get('douban_votes') or 0), 'score': float(ex.get('douban_score') or 0.0),
            'bayes': float(props.get('bayesian_rating') or 3.0),
        }
    rows = list(pool.values())
    if not rows:
        return []
    floors = (20000, 5000, 1000, 0) if (it['quality'] or it['hot']) else (5000, 1000, 0)
    for floor in floors:
        kept = [r for r in rows if r['votes'] >= floor]
        if len(kept) >= top_k:
            rows = kept
            break

    w_sem, w_pop, w_q = 0.55, 0.30, 0.15
    if it['hot']:
        w_sem, w_pop = 0.45, 0.40
    if it['quality']:
        w_q, w_sem, w_pop = w_q + 0.10, w_sem - 0.05, w_pop - 0.05
    lo, hi = min(r['sem'] for r in rows), max(r['sem'] for r in rows)
    for r in rows:
        sem_n = (r['sem'] - lo) / (hi - lo + 1e-9)
        pop_n = min(1.0, math.log10(r['votes'] + 1) / 6.0)
        q_src = (r['score'] - 6.0) / 3.0 if r['score'] > 0 else (r['bayes'] - 3.0) / 1.2
        qual = max(0.0, min(1.0, q_src))
        kw_bonus = sum(w for ks, w in it['groups'] if any(k in r['tags'] for k in ks))
        r['final'] = w_sem * sem_n + w_pop * pop_n + w_q * qual + kw_bonus
    rows.sort(key=lambda r: r['final'], reverse=True)

    out = []
    for rank, r in enumerate(rows[:top_k], 1):
        movie = repo._movie(r['obj'])
        d = dict(movie.public_dict(), semantic_score=round(r['sem'], 8), rank=rank, search_score=round(r['final'], 6))
        d['title'] = clean_title(d.get('title'))
        out.append(d)
    return out
