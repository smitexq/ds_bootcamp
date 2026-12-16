import argparse
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp

US_PER_H = 3.6e9
TYPE_ID = {"view": 0, "favorite": 1, "first_text_message": 2}
TYPE_W = np.array([1.0, 3.0, 5.0], dtype=np.float32)
LABEL_H = 24.0


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


class Ctx:
    pass


def _clean_meta_columns(df, columns=("microcat_id", "location_id", "region_id")):
    """Приводит метаданные к числам; отрицательные ID считает пропусками.

    Так combine_first() сможет заполнить их значениями из истории.
    """
    out = df.copy()
    for col in columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out.loc[out[col] < 0, col] = np.nan
    return out


def _read_history_meta(data_dir, mcols):
    """Берёт первые найденные валидные метаданные объявления.

    Для bucket нужны microcat_id и region_id; location_id необязателен.
    """
    hm = pd.read_parquet(f"{data_dir}/history.parquet", columns=mcols)
    hm = hm.dropna(subset=["item_id"])
    hm = _clean_meta_columns(hm)

    hgood = hm.dropna(subset=["microcat_id", "region_id"])
    hmeta = hgood.drop_duplicates("item_id", keep="first").copy()

    hloc = (
        hm.dropna(subset=["location_id"])
        .drop_duplicates("item_id", keep="first")[['item_id', 'location_id']]
    )
    if len(hmeta):
        hmeta = hmeta.drop(columns=["location_id"]).merge(
            hloc, on="item_id", how="left", validate="one_to_one"
        )
    else:
        hmeta = pd.DataFrame(columns=mcols)

    return hmeta


def _safe_anchor_context(R, c):
    """Добавляет группу, локацию и микрокатегорию опорного объявления."""
    out = R.copy()
    a = out["a"].to_numpy(dtype=np.int64, copy=False)
    valid = (a >= 0) & (a < c.ni)

    ab = np.full(len(out), -1, dtype=np.int64)
    al = np.full(len(out), -1, dtype=np.int64)
    am = np.full(len(out), -1, dtype=np.int64)
    if valid.any():
        av = a[valid]
        ab[valid] = c.bucket[av]
        al[valid] = c.loc[av]
        am[valid] = c.mc[av]

    out["ab"] = ab
    out["al"] = al
    out["am"] = am
    return out


def encode_event_types(event_type, chunk_size=5_000_000):
    """Кодирует типы событий по чанкам, не создавая общий object-массив.

    Неизвестные и пустые типы получают код -1 и удаляются при подготовке.
    """
    n = len(event_type)
    codes = np.full(n, -1, dtype=np.int8)

    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        block = event_type.iloc[start:stop]
        target = codes[start:stop]  # Срез массива codes для текущего блока.

        for name, code in TYPE_ID.items():
            # Сравнение выполняется в Arrow; в NumPy попадает только маска блока.
            mask = block.eq(name).fillna(False).to_numpy(
                dtype=np.bool_, na_value=False, copy=False
            )
            target[mask] = code
            del mask

        del block, target
        if start == 0 or stop == n or (start // chunk_size) % 4 == 0:
            log(f"  event_type encoding: {stop:,}/{n:,}")

    return codes


def prepare(data_dir, debug_frac):
    log("чтение catalog.parquet и requests.parquet")
    cat = pd.read_parquet(f"{data_dir}/catalog.parquet")
    req = pd.read_parquet(f"{data_dir}/requests.parquet")
    mcols = ["item_id", "microcat_id", "location_id", "region_id"]

    log("чтение метаданных history.parquet")
    hmeta = _read_history_meta(data_dir, mcols)

    log("чтение событий history.parquet")
    his = pd.read_parquet(
        f"{data_dir}/history.parquet",
        columns=["user_id", "item_id", "event_type", "event_time_offset_us"],
    )

    if debug_frac < 1.0:
        allu = pd.Series(pd.unique(np.concatenate([his.user_id.values, req.user_id.values])))
        keep = set(allu.sample(frac=debug_frac, random_state=0))
        his = his[his.user_id.isin(keep)]
        req = req[req.user_id.isin(keep)]

    c = Ctx()
    c.items = pd.Index(
        pd.unique(
            np.concatenate(
                [cat.item_id.values, his.item_id.values, req.anchor_item_id.values]
            )
        )
    )
    c.users = pd.Index(pd.unique(np.concatenate([his.user_id.values, req.user_id.values])))
    c.ni, c.nu = len(c.items), len(c.users)

    # Каталог задаёт активность; отрицательные метаданные заполняем из истории.
    cat_meta = _clean_meta_columns(cat[mcols].drop_duplicates("item_id", keep="first")).copy()
    cat_meta["active"] = True
    hist_meta = _clean_meta_columns(hmeta.copy())

    log("=== METADATA COVERAGE BEFORE MERGE ===")
    for source_name, source_df in (("catalog", cat_meta), ("history_meta", hist_meta)):
        if len(source_df):
            mc_ok = source_df["microcat_id"].notna()
            rg_ok = source_df["region_id"].notna()
            pair_ok = mc_ok & rg_ok
            log(
                f"{source_name}: rows={len(source_df):,}; "
                f"microcat_missing={int((~mc_ok).sum()):,}; "
                f"region_missing={int((~rg_ok).sum()):,}; "
                f"valid_pair={int(pair_ok.sum()):,}"
            )

    if len(cat_meta) and len(hist_meta):
        merged = cat_meta.merge(
            hist_meta, on="item_id", how="left", suffixes=("_cat", "_hist"),
            validate="one_to_one"
        )
        for col in ("microcat_id", "location_id", "region_id"):
            # Отрицательные значения с обеих сторон уже заменены на NaN.
            merged[col] = merged[f"{col}_cat"].combine_first(merged[f"{col}_hist"])
        meta_cat = merged[["item_id", "microcat_id", "location_id", "region_id", "active"]]
    else:
        meta_cat = cat_meta[["item_id", "microcat_id", "location_id", "region_id", "active"]]

    # Объявления только из истории считаем неактивными.
    cat_ids = pd.Index(cat_meta.item_id)
    hist_only = hist_meta[~hist_meta.item_id.isin(cat_ids)].copy()
    hist_only["active"] = False
    meta = pd.concat([meta_cat, hist_only], ignore_index=True)
    meta = meta.drop_duplicates("item_id", keep="first").reset_index(drop=True)

    meta["i"] = c.items.get_indexer(meta.item_id)
    meta = meta[meta.i >= 0].copy()
    for col in ("microcat_id", "location_id", "region_id"):
        meta[col] = pd.to_numeric(meta[col], errors="coerce").fillna(-1).astype(np.int64)

    # Восстанавливаем регион по локации, если связь однозначна:
    # минимум 5 записей и не менее 98% указывают на один регион.
    loc_region_rows = meta[(meta.location_id >= 0) & (meta.region_id >= 0)]
    if len(loc_region_rows):
        lr = (loc_region_rows.groupby(["location_id", "region_id"]).size()
              .rename("n").reset_index())
        lr = lr.sort_values(["location_id", "n", "region_id"],
                            ascending=[True, False, True])
        lr_top = lr.drop_duplicates("location_id", keep="first").copy()
        lr_tot = lr.groupby("location_id")["n"].sum()
        lr_top["share"] = (
            lr_top["n"].to_numpy(dtype=np.float64)
            / lr_top["location_id"].map(lr_tot).to_numpy(dtype=np.float64)
        )
        loc_to_region = lr_top[(lr_top["n"] >= 5) & (lr_top["share"] >= 0.98)]             .set_index("location_id")["region_id"]
        miss_region = (meta.region_id < 0) & (meta.location_id >= 0)
        inferred_region = meta.loc[miss_region, "location_id"].map(loc_to_region)
        meta.loc[miss_region, "region_id"] = inferred_region.fillna(-1).astype(np.int64)
        log(f"region imputed from location: {int(inferred_region.notna().sum()):,}")

    # Каждому сочетанию микрокатегории и региона соответствует свой bucket.
    valid_pair = (meta.microcat_id >= 0) & (meta.region_id >= 0)
    meta["bucket"] = -1
    if valid_pair.any():
        meta.loc[valid_pair, "bucket"] = (
            meta.loc[valid_pair]
            .groupby(["microcat_id", "region_id"], sort=True)
            .ngroup()
            .astype(np.int64)
        )

    c.mc = np.full(c.ni, -1, dtype=np.int64)
    c.loc = np.full(c.ni, -1, dtype=np.int64)
    c.bucket = np.full(c.ni, -1, dtype=np.int64)
    c.active = np.zeros(c.ni, dtype=bool)
    mi = meta.i.to_numpy(dtype=np.int64)
    c.mc[mi] = meta.microcat_id.to_numpy(dtype=np.int64)
    c.loc[mi] = meta.location_id.to_numpy(dtype=np.int64)
    c.bucket[mi] = meta.bucket.to_numpy(dtype=np.int64)
    c.active[mi] = meta.active.to_numpy(dtype=bool)

    nb = int(meta.bucket.max()) + 1 if len(meta) and meta.bucket.max() >= 0 else 0
    c.bsize = np.bincount(
        c.bucket[c.active & (c.bucket >= 0)], minlength=max(nb, 1)
    ).astype(np.float32)
    c.bucket_mc = np.full(max(nb, 1), -1, dtype=np.int64)
    c.bucket_region = np.full(max(nb, 1), -1, dtype=np.int64)
    if valid_pair.any():
        bmeta = meta.loc[valid_pair, ["bucket", "microcat_id", "region_id"]].drop_duplicates("bucket")
        bi = bmeta.bucket.to_numpy(dtype=np.int64)
        c.bucket_mc[bi] = bmeta.microcat_id.to_numpy(dtype=np.int64)
        c.bucket_region[bi] = bmeta.region_id.to_numpy(dtype=np.int64)

    log("кодирование event_type (чанками, без object-массива)")
    typ_codes = encode_event_types(his["event_type"])

    c.h = pd.DataFrame(
        {
            "u": c.users.get_indexer(his.user_id).astype(np.int32),
            "i": c.items.get_indexer(his.item_id).astype(np.int32),
            "typ": typ_codes,
            "t": (his.event_time_offset_us.values / US_PER_H).astype(np.float32),
        }
    )
    del typ_codes
    hist_meta_ids = pd.Index(hmeta.item_id)
    del his, hmeta, hist_meta
    c.h = c.h[(c.h.typ >= 0) & (c.h.u >= 0) & (c.h.i >= 0)].reset_index(drop=True)
    c.h["w"] = TYPE_W[c.h.typ.values]

    c.req = pd.DataFrame(
        {
            "rq": np.arange(len(req), dtype=np.int64),
            "rid": req.request_id.values,
            "u": c.users.get_indexer(req.user_id).astype(np.int64),
            "a": c.items.get_indexer(req.anchor_item_id).astype(np.int64),
            "t": req.anchor_view_offset_us.values / US_PER_H,
        }
    )
    c.req = _safe_anchor_context(c.req, c)

    # Проверяем, насколько заполнены метаданные.
    n_req = len(c.req)
    valid_idx = (c.req.a.to_numpy() >= 0) & (c.req.a.to_numpy() < c.ni)
    valid_bucket = c.req.ab.to_numpy() >= 0
    active_bucket = np.zeros(n_req, dtype=bool)
    if len(c.bsize):
        ix = np.flatnonzero(valid_bucket)
        active_bucket[ix] = c.bsize[c.req.ab.to_numpy()[ix]] > 0

    anchor_a = c.req.a.to_numpy(dtype=np.int64)
    anchor_ids = np.empty(n_req, dtype=object)
    anchor_ids[:] = None
    if valid_idx.any():
        anchor_ids[valid_idx] = c.items[anchor_a[valid_idx]]
    catalog_ids = pd.Index(cat.item_id)
    anchor_in_catalog = pd.Series(anchor_ids).isin(catalog_ids).to_numpy()
    anchor_in_hist_meta = pd.Series(anchor_ids).isin(hist_meta_ids).to_numpy()

    log("=== DIAGNOSTICS: REQUEST ANCHORS ===")
    log(f"requests={n_req:,}")
    log(f"anchor index missing={int((~valid_idx).sum()):,}")
    log(f"anchor in catalog={int(anchor_in_catalog.sum()):,}")
    log(f"anchor found in valid history metadata={int(anchor_in_hist_meta.sum()):,}")
    log(f"anchor bucket missing={int((~valid_bucket).sum()):,}")
    log(f"valid bucket with active catalog items={int(active_bucket.sum()):,}")
    log(f"catalog items={int(c.active.sum()):,}")
    log(f"active catalog items without bucket={int((c.active & (c.bucket < 0)).sum()):,}")
    log(f"history events={len(c.h):,}; users={c.nu:,}; items={c.ni:,}")
    return c


def sample_requests(c, T, window, n, seed=0, pos_only=True):
    """Создаёт исторические запросы для временной проверки."""
    h = c.h
    v = h[(h.typ == 0) & (h.t >= T - window) & (h.t < T)].copy()
    if pos_only:
        m = h[(h.typ == 2) & (h.t >= T) & (h.t < T + LABEL_H)]
        v = v[v.u.isin(np.unique(m.u.values))]

    # Берём один anchor на пользователя, чтобы активные пользователи не перевешивали выборку.
    v = v.sample(frac=1.0, random_state=seed).drop_duplicates("u")
    v = v[(v.i >= 0) & (v.i < c.ni)]
    v = v[c.bucket[v.i.values] >= 0]
    if len(v) > n:
        v = v.sample(n, random_state=seed)

    R = pd.DataFrame(
        {
            "rq": np.arange(len(v), dtype=np.int64),
            "rid": [f"s{T}_{k}" for k in range(len(v))],
            "u": v.u.values.astype(np.int64),
            "a": v.i.values.astype(np.int64),
            "t": v.t.values.astype(np.float64),
        }
    )
    return _safe_anchor_context(R, c)


def build_matrix(h, T, nu, ni, tau, cap_u=100, cap_i=300):
    d = h[["u", "i", "t", "w"]].copy()
    d["x"] = d.w.values * np.exp(-(T - d.t.values) / tau)
    d = d.groupby(["u", "i"], as_index=False).agg(x=("x", "sum"), t=("t", "max"))
    d = d.sort_values("t", ascending=False)
    d = d.groupby("u").head(cap_u)
    d = d.groupby("i").head(cap_i)
    X = sp.csr_matrix(
        (d.x.values.astype(np.float32), (d.u.values, d.i.values)), shape=(nu, ni)
    )
    nnz = np.diff(X.indptr)
    scale = (1.0 / np.log2(2.0 + nnz)).astype(np.float32)
    Xs = (sp.diags(scale) @ X).tocsr()
    deg = np.asarray(X.sum(0)).ravel().astype(np.float32)
    return X.T.tocsr(), Xs, deg


def item_feats(h, T, ni):
    f = {}
    for name, typ in (("v", 0), ("f", 1), ("m", 2)):
        hh = h[h.typ == typ]
        for wn, wh in (("1d", 24.0), ("7d", 168.0), ("all", 1e9)):
            m = hh[hh.t >= T - wh]
            f[f"{name}_{wn}"] = np.bincount(m.i.values, minlength=ni).astype(np.float32)
    g = h.groupby("i").t.agg(["min", "max"])
    first = np.full(ni, np.nan, np.float32)
    last = np.full(ni, np.nan, np.float32)
    first[g.index.values] = g["min"].values
    last[g.index.values] = g["max"].values
    f["age_first"] = T - first
    f["age_last"] = T - last
    return f


def cooc_cands(Xt, Xs, deg, anchors, c, topk, anchor_bucket_map=None, chunk=512):
    """Подбирает похожие объявления из группы опорного объявления."""
    anchors = np.asarray(anchors, dtype=np.int64)
    anchors = anchors[(anchors >= 0) & (anchors < c.ni)]
    if anchor_bucket_map is None:
        anchor_bucket_map = {}
    anchors = np.asarray(
        [a for a in anchors if anchor_bucket_map.get(int(a), int(c.bucket[a])) >= 0],
        dtype=np.int64,
    )
    out = []
    for s in range(0, len(anchors), chunk):
        a = anchors[s : s + chunk]
        S = (Xt[a] @ Xs).tocoo()
        r, col, v = S.row, S.col, S.data
        an = a[r]
        ab = np.fromiter(
            (anchor_bucket_map.get(int(x), int(c.bucket[x])) for x in an),
            dtype=np.int64, count=len(an)
        )
        m = c.active[col] & (c.bucket[col] == ab) & (col != an) & (ab >= 0)
        an, col, v = an[m], col[m], v[m]
        if len(v) == 0:
            continue
        cos = v / (np.sqrt(deg[an] * deg[col]) + 1.0)
        d = pd.DataFrame({"a": an, "c": col, "cooc": v, "cos": cos})
        d = d.sort_values(["a", "cos"], ascending=[True, False]).groupby("a").head(topk)
        out.append(d)
    if not out:
        return pd.DataFrame({"a": [], "c": [], "cooc": [], "cos": []})
    return pd.concat(out, ignore_index=True)


def infer_anchor_buckets(Xt, Xs, deg, anchors, c, top_neighbors=100,
                         min_support=3, min_share=0.28, chunk=256):
    """Определяет группу опорного объявления по похожим объявлениям с известными метаданными.

    Группа назначается, только если с ней согласны несколько соседей.
    Кандидаты фильтруются по выбранным микрокатегории и региону.
    """
    anchors = np.unique(np.asarray(anchors, dtype=np.int64))
    anchors = anchors[(anchors >= 0) & (anchors < c.ni) & (c.bucket[anchors] < 0)]
    inferred = {}
    conf = {}
    support_map = {}
    if not len(anchors):
        return inferred, conf, support_map

    for start in range(0, len(anchors), chunk):
        aa = anchors[start:start + chunk]
        S = (Xt[aa] @ Xs).tocsr()
        for row_idx, anchor in enumerate(aa):
            lo, hi = S.indptr[row_idx], S.indptr[row_idx + 1]
            cols = S.indices[lo:hi]
            vals = S.data[lo:hi]
            if len(cols) == 0:
                continue
            good = (cols != anchor) & c.active[cols] & (c.bucket[cols] >= 0)
            cols = cols[good]
            vals = vals[good]
            if len(cols) < min_support:
                continue
            sim = vals / (np.sqrt(deg[anchor] * deg[cols]) + 1.0)
            if len(sim) > top_neighbors:
                take = np.argpartition(sim, -top_neighbors)[-top_neighbors:]
                cols, sim = cols[take], sim[take]
            b = c.bucket[cols]
            # Учитываем косинусное сходство и число соседей в каждой группе.
            unique_b, inv = np.unique(b, return_inverse=True)
            weights = np.bincount(inv, weights=sim, minlength=len(unique_b))
            counts = np.bincount(inv, minlength=len(unique_b))
            j = int(np.argmax(weights))
            total = float(weights.sum())
            share = float(weights[j] / total) if total > 0 else 0.0
            if int(counts[j]) >= min_support and share >= min_share:
                bb = int(unique_b[j])
                inferred[int(anchor)] = bb
                conf[int(anchor)] = share
                support_map[int(anchor)] = int(counts[j])

        done = min(start + len(aa), len(anchors))
        if start == 0 or done == len(anchors) or (start // chunk) % 4 == 0:
            log(f"  bucket inference: {done:,}/{len(anchors):,}; inferred={len(inferred):,}")

    return inferred, conf, support_map


def _message_keys(hu, ni):
    msg = hu[hu.typ == 2]
    if len(msg) == 0:
        return np.empty(0, dtype=np.int64)
    return np.unique(msg.u.values.astype(np.int64) * ni + msg.i.values.astype(np.int64))


def build(c, T, R, tau, ncand=100, npop=60, topk_anchor=150,
          cooc_share=0.8, with_labels=True, expand_pop_top=300):
    """Формирует кандидатов и признаки в группе опорного объявления."""
    ni = c.ni
    R = _safe_anchor_context(R, c)
    h = c.h[c.h.t < T]
    log(f"  state T={T}: events={len(h):,}")
    Xt, Xs, deg = build_matrix(h, T, c.nu, ni, tau)

    # Для опорного объявления без метаданных определяем bucket по активным похожим объявлениям.
    # При слабом или неоднозначном голосовании bucket не назначаем.
    missing_anchor_ids = np.unique(R.loc[R.ab < 0, "a"].to_numpy(dtype=np.int64))
    inferred_map, inferred_conf, inferred_support = infer_anchor_buckets(
        Xt, Xs, deg, missing_anchor_ids, c,
        top_neighbors=100, min_support=3, min_share=0.28, chunk=256,
    )
    if inferred_map:
        mask = R.ab < 0
        R.loc[mask, "ab"] = R.loc[mask, "a"].map(inferred_map).fillna(-1).astype(np.int64)
        # Берём микрокатегорию из найденного bucket для пользовательских признаков.
        valid_mask = R.ab >= 0
        R.loc[valid_mask, "am"] = R.loc[valid_mask, "ab"].map(
            lambda b: c.bucket_mc[int(b)] if int(b) < len(c.bucket_mc) else -1
        ).astype(np.int64)
    R["bucket_inferred"] = R["a"].map(lambda x: int(x) in inferred_map).astype(np.int8)
    R["bucket_confidence"] = R["a"].map(inferred_conf).fillna(1.0).astype(np.float32)
    log(f"  inferred anchor buckets={len(inferred_map):,}/{len(missing_anchor_ids):,}")

    pf = item_feats(h, T, ni)
    pop_score = pf["v_7d"] + 3 * pf["f_7d"] + 5 * pf["m_7d"] + 0.1 * pf["v_all"]
    pop1 = pf["v_1d"] + 3 * pf["f_1d"] + 5 * pf["m_1d"]

    hu = h[h.u.isin(R.u.unique())]
    msg_keys = _message_keys(hu, ni)
    view = hu[hu.typ == 0]
    fav = hu[hu.typ == 1]
    view_keys = np.unique(view.u.values.astype(np.int64) * ni + view.i.values.astype(np.int64)) if len(view) else np.empty(0, np.int64)
    fav_keys = np.unique(fav.u.values.astype(np.int64) * ni + fav.i.values.astype(np.int64)) if len(fav) else np.empty(0, np.int64)

    valid_R = R[R.ab >= 0].copy()
    log(f"  anchors valid bucket={len(valid_R):,}/{len(R):,}")

    # --- Кандидаты по совместным действиям
    anchors = np.unique(valid_R.a.values)
    anchor_bucket_map = (
        valid_R.drop_duplicates("a").set_index("a")["ab"].astype(int).to_dict()
    )
    cd = cooc_cands(Xt, Xs, deg, anchors, c, topk_anchor,
                    anchor_bucket_map=anchor_bucket_map)
    if len(cd) and len(valid_R):
        C = valid_R[["rq", "u", "a"]].merge(cd, on="a", how="inner")
        C = C[(C.c != C.a) & ~np.isin(C.u.values.astype(np.int64) * ni + C.c.values, msg_keys)]
        C["src"] = 1
        C["pre"] = C["cos"]
        C = C.sort_values(["rq", "pre"], ascending=[True, False]).drop_duplicates(["rq", "c"])
    else:
        C = pd.DataFrame(columns=["rq", "u", "a", "c", "cooc", "cos", "src", "pre"])

    # --- Популярные кандидаты: только активные объявления с валидным bucket.
    idx = np.flatnonzero(c.active & (c.bucket >= 0))
    base = pd.DataFrame(
        {"c": idx, "b": c.bucket[idx], "l": c.loc[idx], "ps": pop_score[idx], "p1": pop1[idx]}
    )
    npop2 = max(npop // 2, 1)

    if len(base) and len(valid_R):
        P12 = pd.concat(
            [
                base.sort_values(["b", "ps"], ascending=[True, False]).groupby("b").head(npop),
                base.sort_values(["b", "p1"], ascending=[True, False]).groupby("b").head(npop2),
            ],
            ignore_index=True,
        ).drop_duplicates(["b", "c"])[["c", "b", "ps"]]

        P3 = (
            base.sort_values(["b", "l", "ps"], ascending=[True, True, False])
            .groupby(["b", "l"])
            .head(npop2)
        )
        Rl = valid_R[["rq", "u", "a", "ab", "al"]]
        PRa = Rl.merge(P12, left_on="ab", right_on="b", how="inner")
        PRb = Rl.merge(P3[["c", "b", "l", "ps"]], left_on=["ab", "al"], right_on=["b", "l"], how="inner")
        PR = pd.concat([PRa, PRb[PRa.columns]], ignore_index=True).drop_duplicates(["rq", "c"])
        PR = PR[(PR.c != PR.a) & ~np.isin(PR.u.values.astype(np.int64) * ni + PR.c.values, msg_keys)]
        PR = PR[["rq", "u", "a", "c", "ps"]].rename(columns={"ps": "pre"})
        PR["src"] = 0
        PR = PR.sort_values(["rq", "pre"], ascending=[True, False]).drop_duplicates(["rq", "c"])
    else:
        PR = pd.DataFrame(columns=["rq", "u", "a", "c", "pre", "src"])

    # Если кандидатов мало, расширяем список популярных объявлений.
    # Так фильтр сообщений не оставит запрос без рекомендаций.
    pair_frames = []
    if len(C):
        pair_frames.append(C[["rq", "c"]])
    if len(PR):
        pair_frames.append(PR[["rq", "c"]])
    if pair_frames:
        counts = pd.concat(pair_frames, ignore_index=True).drop_duplicates().groupby("rq").size()
    else:
        counts = pd.Series(dtype=np.int64)
    need_ids = valid_R.loc[valid_R.rq.map(counts).fillna(0).to_numpy() < ncand, "rq"].to_numpy()

    n_expanded_rows = 0
    if len(need_ids) and len(base):
        Rneed = valid_R[valid_R.rq.isin(need_ids)][["rq", "u", "a", "ab", "al"]]
        top_b = max(int(expand_pop_top), int(ncand * 2))
        PB = (
            base.sort_values(["b", "ps"], ascending=[True, False])
            .groupby("b")
            .head(top_b)[["c", "b", "ps"]]
        )
        PL = (
            base.sort_values(["b", "l", "ps"], ascending=[True, True, False])
            .groupby(["b", "l"])
            .head(max(ncand, 100))[["c", "b", "l", "ps"]]
        )
        E1 = Rneed.merge(PB, left_on="ab", right_on="b", how="inner")
        E2 = Rneed.merge(PL, left_on=["ab", "al"], right_on=["b", "l"], how="inner")
        E = pd.concat([E1, E2[E1.columns]], ignore_index=True).drop_duplicates(["rq", "c"])
        E = E[(E.c != E.a) & ~np.isin(E.u.values.astype(np.int64) * ni + E.c.values, msg_keys)]
        E = E[["rq", "u", "a", "c", "ps"]].rename(columns={"ps": "pre"})
        E["src"] = 0
        if len(E):
            E = E.sort_values(["rq", "pre"], ascending=[True, False]).drop_duplicates(["rq", "c"])
            # Добавляем расширенный список к популярным кандидатам без дублей.
            PR = pd.concat([PR, E], ignore_index=True).sort_values(
                ["rq", "pre"], ascending=[True, False]
            ).drop_duplicates(["rq", "c"])
            n_expanded_rows = len(E)

    # --- Доли источников и добор недостающих кандидатов
    if len(C):
        C = C.sort_values(["rq", "pre"], ascending=[True, False]).copy()
        C["_src_rank"] = C.groupby("rq").cumcount()
    else:
        C["_src_rank"] = pd.Series(dtype=np.int64)
    if len(PR):
        PR = PR.sort_values(["rq", "pre"], ascending=[True, False]).copy()
        PR["_src_rank"] = PR.groupby("rq").cumcount()
    else:
        PR["_src_rank"] = pd.Series(dtype=np.int64)

    cooc_quota = int(round(ncand * float(np.clip(cooc_share, 0.0, 1.0))))
    pop_quota = ncand - cooc_quota
    cols = ["rq", "u", "a", "c", "cooc", "cos", "src", "pre"]
    C_main = C[C._src_rank < cooc_quota] if len(C) else pd.DataFrame(columns=cols)
    P_main = PR[PR._src_rank < pop_quota] if len(PR) else pd.DataFrame(columns=cols)
    main = pd.concat([C_main.reindex(columns=cols), P_main.reindex(columns=cols)], ignore_index=True)
    main = main.drop_duplicates(["rq", "c"])

    C_tail = C[C._src_rank >= cooc_quota].copy() if len(C) else pd.DataFrame(columns=cols + ["_src_rank"])
    if len(C_tail):
        C_tail["_fill_rank"] = C_tail["_src_rank"] - cooc_quota
    P_tail = PR[PR._src_rank >= pop_quota].copy() if len(PR) else pd.DataFrame(columns=cols + ["_src_rank"])
    if len(P_tail):
        P_tail["_fill_rank"] = P_tail["_src_rank"] - pop_quota
    tail_parts = []
    if len(C_tail):
        tail_parts.append(C_tail.reindex(columns=cols + ["_fill_rank"]))
    if len(P_tail):
        tail_parts.append(P_tail.reindex(columns=cols + ["_fill_rank"]))
    if tail_parts:
        tail = pd.concat(tail_parts, ignore_index=True)
        used = main.groupby("rq").size()
        tail["_need"] = (ncand - tail.rq.map(used).fillna(0)).clip(lower=0)
        tail = tail.sort_values(["rq", "_fill_rank", "src", "pre"], ascending=[True, True, False, False])
        tail["_fill_pos"] = tail.groupby("rq").cumcount()
        tail = tail[tail._fill_pos < tail._need]
        F = pd.concat([main[cols], tail[cols]], ignore_index=True)
    else:
        F = main[cols].copy()

    F = F.drop_duplicates(["rq", "c"])
    F = F.sort_values(["rq", "src", "pre"], ascending=[True, False, False])
    F = F.groupby("rq", sort=False).head(ncand).reset_index(drop=True)
    if len(F):
        F[["cooc", "cos"]] = F[["cooc", "cos"]].fillna(0.0)
    else:
        F["cooc"] = pd.Series(dtype=np.float32)
        F["cos"] = pd.Series(dtype=np.float32)

    # Проверяем покрытие кандидатами.
    n_with = int(F.rq.nunique()) if len(F) else 0
    n_empty = int(len(R) - n_with)
    log(f"  candidates: requests={len(R):,}, with_candidates={n_with:,}, empty={n_empty:,}, expanded_pop_rows={n_expanded_rows:,}")

    cc = F.c.to_numpy(dtype=np.int64)
    aa = F.a.to_numpy(dtype=np.int64)
    uu = F.u.to_numpy(dtype=np.int64)

    # --- Признаки кандидатов
    for k, arr in pf.items():
        F[k] = arr[cc]
    F["pop"] = pop_score[cc]
    F["ctr"] = (pf["m_all"][cc] + 0.1) / (pf["v_all"][cc] + 20.0)
    F["deg_c"] = deg[cc]
    F["deg_a"] = deg[aa]
    F["a_v7"] = pf["v_7d"][aa]
    F["same_loc"] = (c.loc[cc] == c.loc[aa]).astype(np.int8)
    if len(F):
        F["bsize"] = c.bsize[c.bucket[cc]]
    else:
        F["bsize"] = pd.Series(dtype=np.float32)
    keys = uu * ni + cc
    F["seen"] = np.isin(keys, view_keys).astype(np.int8)
    F["faved"] = np.isin(keys, fav_keys).astype(np.int8)
    ulen = np.bincount(hu.u.values, minlength=c.nu)
    F["u_len"] = ulen[uu]
    if len(F):
        cnt = pd.Series(1, index=pd.MultiIndex.from_arrays([hu.u.values, c.mc[hu.i.values]])).groupby(level=[0, 1]).sum()
        rq_to_am = R.drop_duplicates("rq").set_index("rq")["am"]
        a_mc = F["rq"].map(rq_to_am).fillna(-1).to_numpy(dtype=np.int64)
        F["u_mc"] = cnt.reindex(pd.MultiIndex.from_arrays([uu, a_mc])).fillna(0).values
        F["bucket_inferred"] = F["rq"].map(R.drop_duplicates("rq").set_index("rq")["bucket_inferred"]).fillna(0).astype(np.int8)
        F["bucket_confidence"] = F["rq"].map(R.drop_duplicates("rq").set_index("rq")["bucket_confidence"]).fillna(1.0).astype(np.float32)
        g = F.groupby("rq")
        F["cos_rank"] = g["cos"].rank(ascending=False, method="first")
        F["pop_rank"] = g["pop"].rank(ascending=False, method="first")
        F["cos_rel"] = F.cos / (g["cos"].transform("max") + 1e-9)
    else:
        F["u_mc"] = pd.Series(dtype=np.float32)
        F["bucket_inferred"] = pd.Series(dtype=np.int8)
        F["bucket_confidence"] = pd.Series(dtype=np.float32)
        F["cos_rank"] = pd.Series(dtype=np.float32)
        F["pop_rank"] = pd.Series(dtype=np.float32)
        F["cos_rel"] = pd.Series(dtype=np.float32)

    rel = None
    if with_labels:
        L = c.h[(c.h.typ == 2) & (c.h.t >= T) & (c.h.t < T + LABEL_H)][["u", "i"]].drop_duplicates()
        L = L[L.u.isin(R.u.unique())]
        if len(L):
            L = L[~np.isin(L.u.values.astype(np.int64) * ni + L.i.values.astype(np.int64), msg_keys)]
        rel = R[["rq", "u", "a", "ab"]].merge(L.astype({"u": np.int64}), on="u")
        if len(rel):
            valid_i = (rel.i.values >= 0) & (rel.i.values < c.ni)
            rel = rel[valid_i]
            rel = rel[(c.bucket[rel.i.values] == rel.ab.values) & c.active[rel.i.values] & (rel.i != rel.a)]
            rel = rel[["rq", "i"]].drop_duplicates()
        else:
            rel = pd.DataFrame(columns=["rq", "i"])
        if len(F):
            F["y"] = np.isin(
                F.rq.values.astype(np.int64) * ni + F.c.values.astype(np.int64),
                rel.rq.values.astype(np.int64) * ni + rel.i.values.astype(np.int64),
            ).astype(np.int8)
        else:
            F["y"] = pd.Series(dtype=np.int8)
    return F, rel


def feat_cols(F):
    drop = {"rq", "u", "a", "c", "y", "pre", "score"}
    return [x for x in F.columns if x not in drop]


def evaluate(F, rel, score_col, k=10):
    if rel is None or rel.empty:
        return 0.0, 0.0
    nrel = rel.groupby("rq").size()
    valid = nrel.index.values
    D = F[F.rq.isin(valid)].sort_values(["rq", score_col], ascending=[True, False])
    rank = D.groupby("rq").cumcount().values + 1
    top = rank <= k
    dcg = pd.Series((D.y.values / np.log2(rank + 1.0))[top], index=D.rq.values[top]).groupby(level=0).sum()
    idcg = nrel.map(lambda n: (1.0 / np.log2(np.arange(2, min(k, n) + 2))).sum())
    ndcg = (dcg.reindex(valid).fillna(0.0) / idcg.reindex(valid)).mean()
    hit = pd.Series(D.y.values[top], index=D.rq.values[top]).groupby(level=0).sum()
    rec = (hit.reindex(valid).fillna(0.0) / nrel).mean()
    return float(ndcg), float(rec)


def recall100(F, rel, only_cooc=False):
    if rel is None or rel.empty:
        return 0.0
    nrel = rel.groupby("rq").size()
    D = F[F.rq.isin(nrel.index.values)]
    if only_cooc:
        D = D[D.src == 1]
    return float((D.groupby("rq").y.sum().reindex(nrel.index).fillna(0.0) / nrel).mean())


def save_candidate_diagnostics(R, F, out_dir):
    cnt = F.groupby("rq").size() if len(F) else pd.Series(dtype=np.int64)
    d = R[["rq", "rid", "u", "a", "t", "ab", "al", "am"]].copy()
    d["candidate_count"] = d.rq.map(cnt).fillna(0).astype(np.int32)
    d["has_candidates"] = d.candidate_count > 0
    if "bucket_inferred" in R.columns:
        d["bucket_inferred"] = R["bucket_inferred"].values
        d["bucket_confidence"] = R["bucket_confidence"].values
    d.to_csv(os.path.join(out_dir, "diagnostics.csv"), index=False, encoding="utf-8")

    log("=== DIAGNOSTICS: CANDIDATE DISTRIBUTION ===")
    log(f"requests={len(d):,}")
    log(f"with_candidates={int(d.has_candidates.sum()):,}")
    log(f"empty={int((~d.has_candidates).sum()):,}")
    log(f"avg_candidates={d.candidate_count.mean():.3f}")
    log("candidate_count quantiles:", d.candidate_count.quantile([0, .25, .5, .75, .9, .99, 1]).to_dict())
    log(f"saved: {os.path.join(out_dir, 'diagnostics.csv')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--debug-frac", type=float, default=1.0)
    ap.add_argument("--n-train-req", type=int, default=60000)
    ap.add_argument("--n-val-req", type=int, default=30000)
    ap.add_argument("--tau-hours", type=float, default=168.0)
    ap.add_argument("--ncand", type=int, default=100)
    ap.add_argument("--cooc-share", type=float, default=0.8)
    ap.add_argument("--trees", type=int, default=600)
    ap.add_argument("--expand-pop-top", type=int, default=300)
    ap.add_argument("--diagnose-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    log("загрузка")
    c = prepare(a.data, a.debug_frac)
    tmin = float(c.h.t.min())
    log(f"users={c.nu:,} items={c.ni:,} events={len(c.h):,} history span={-tmin:.1f}h requests={len(c.req):,}")

    if a.diagnose_only:
        log("diagnose-only: строим кандидатов на T=0, без обучения")
        Fte, _ = build(
            c, 0.0, c.req, a.tau_hours, a.ncand,
            cooc_share=a.cooc_share, with_labels=False,
            expand_pop_top=a.expand_pop_top,
        )
        save_candidate_diagnostics(c.req, Fte, a.out)
        # Сохраняем примеры кандидатов для быстрой проверки.
        if len(Fte):
            Fte[["rq", "u", "a", "c", "src", "pre"]].to_csv(
                os.path.join(a.out, "candidate_sample.csv"), index=False, encoding="utf-8"
            )
        return

    lag = -c.req.t.values
    lag = lag[np.isfinite(lag)]
    window = float(np.clip(np.quantile(lag, 0.99), 1.0, 72.0)) if len(lag) else 6.0
    log(f"окно опорных просмотров для валидации: {window:.1f}ч")

    T_tr, T_val = -2 * LABEL_H, -LABEL_H
    log("train/val датасеты")
    Rtr = sample_requests(c, T_tr, window, a.n_train_req, seed=1)
    Rva = sample_requests(c, T_val, window, a.n_val_req, seed=2)
    Ftr, reltr = build(c, T_tr, Rtr, a.tau_hours, a.ncand,
                       cooc_share=a.cooc_share, expand_pop_top=a.expand_pop_top)
    Fva, relva = build(c, T_val, Rva, a.tau_hours, a.ncand,
                       cooc_share=a.cooc_share, expand_pop_top=a.expand_pop_top)
    log(f"train rows={len(Ftr):,}; val rows={len(Fva):,}")

    metrics = {"window_h": window}
    metrics["val_recall100_union"] = recall100(Fva, relva)
    metrics["val_recall100_cooc_only"] = recall100(Fva, relva, only_cooc=True)
    if len(Fva):
        Fva["s_pop"] = Fva["pop"]
        Fva["s_cos"] = Fva["src"] * 1e6 + Fva["pre"]
        metrics["val_ndcg10_pop"], _ = evaluate(Fva, relva, "s_pop")
        metrics["val_ndcg10_cooc"], _ = evaluate(Fva, relva, "s_cos")

    pos_tr = Ftr.groupby("rq").y.transform("max") > 0 if len(Ftr) else pd.Series(dtype=bool)
    pos_va = Fva.groupby("rq").y.transform("max") > 0 if len(Fva) else pd.Series(dtype=bool)
    Ft = Ftr[pos_tr].sort_values("rq") if len(Ftr) else Ftr.copy()
    Fv = Fva[pos_va].sort_values("rq") if len(Fva) else Fva.copy()
    cols = feat_cols(Ft)
    cols = [x for x in cols if not x.startswith("s_")]
    if Ft.empty or Fv.empty:
        raise RuntimeError(
            "Недостаточно позитивных train/validation groups. "
            "Сначала запустите --diagnose-only и проверьте diagnostics.csv."
        )

    log(f"обучение LGBMRanker: groups train={Ft.rq.nunique():,} val={Fv.rq.nunique():,}, feats={len(cols)}")
    model_params = dict(
        objective="lambdarank", learning_rate=0.05, num_leaves=63,
        min_child_samples=50, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, verbose=-1,
        random_state=17, n_jobs=-1,
    )
    model = lgb.LGBMRanker(n_estimators=a.trees, **model_params)
    model.fit(
        Ft[cols], Ft.y, group=Ft.groupby("rq").size().values,
        eval_set=[(Fv[cols], Fv.y)], eval_group=[Fv.groupby("rq").size().values],
        eval_at=[10], callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    Fva["score"] = model.predict(Fva[cols])
    metrics["val_ndcg10_model"], metrics["val_recall10_model"] = evaluate(Fva, relva, "score")
    best_iter = int(model.best_iteration_ or a.trees)
    metrics["best_iter"] = best_iter
    metrics["cooc_share"] = float(a.cooc_share)
    metrics["train_positive_groups"] = int(Ft.rq.nunique())
    metrics["val_positive_groups"] = int(Fv.rq.nunique())
    imp = sorted(zip(cols, model.feature_importances_), key=lambda x: -x[1])
    metrics["top_features"] = [f"{k}:{int(v)}" for k, v in imp[:12]]
    log(json.dumps(metrics, ensure_ascii=False, indent=1))

    # Переобучаем модель на обучающей и проверочной выборках.
    Fv_final = Fv.copy()
    Fv_final["rq"] = Fv_final["rq"].astype(np.int64) + int(Ft.rq.max()) + 1
    F_final = pd.concat([Ft, Fv_final], ignore_index=True).sort_values("rq")
    final_groups = F_final.groupby("rq", sort=True).size().values
    log(f"финальное обучение train+val: groups={len(final_groups):,}, iter={best_iter}")
    final_model = lgb.LGBMRanker(n_estimators=best_iter, **model_params)
    final_model.fit(F_final[cols], F_final.y, group=final_groups)

    log("тест: T=0")
    Rte = _safe_anchor_context(c.req, c)
    Fte, _ = build(
        c, 0.0, Rte, a.tau_hours, a.ncand,
        cooc_share=a.cooc_share, with_labels=False,
        expand_pop_top=a.expand_pop_top,
    )
    save_candidate_diagnostics(Rte, Fte, a.out)

    if len(Fte):
        Fte["score"] = final_model.predict(Fte[cols])
        top = Fte.sort_values(
            ["rq", "score", "c"], ascending=[True, False, True], kind="mergesort"
        ).groupby("rq").head(10)
        itemstr = np.asarray(c.items.astype(str))
        top = top.assign(s=itemstr[top.c.values])
        s = top.groupby("rq").s.agg(" ".join)
    else:
        s = pd.Series(dtype=object)

    ans = pd.DataFrame(
        {"request_id": Rte.rid.values,
         "item_ids": s.reindex(Rte.rq.values).fillna("").values}
    )
    if ans.request_id.duplicated().any():
        raise RuntimeError("В requests.parquet обнаружены повторяющиеся request_id")
    for row in ans.item_ids:
        ids = row.split() if isinstance(row, str) and row else []
        if len(ids) != len(set(ids)):
            raise RuntimeError("В выдаче обнаружены повторяющиеся item_id")

    ans.to_csv(os.path.join(a.out, "answer.csv"), index=False, encoding="utf-8")
    metrics["test_requests"] = int(len(ans))
    metrics["test_empty_answers"] = int((ans.item_ids == "").sum())
    metrics["test_avg_items"] = float(ans.item_ids.str.split().str.len().fillna(0).mean())
    metrics["test_candidate_coverage"] = float(1.0 - metrics["test_empty_answers"] / max(len(ans), 1))
    metrics["test_bucket_inferred_requests"] = int(Rte.get("bucket_inferred", pd.Series(0, index=Rte.index)).sum())
    with open(os.path.join(a.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1)
    log("готово:", os.path.join(a.out, "answer.csv"))


if __name__ == "__main__":
    main()
