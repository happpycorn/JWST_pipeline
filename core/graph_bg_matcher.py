import os
import json
import hashlib
import warnings
from pathlib import Path
import numpy as np
from tqdm import tqdm
from astropy.io import fits
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr
from reproject import reproject_interp
from jwst import datamodels
from concurrent.futures import ProcessPoolExecutor, as_completed

try:
    from config import (
        PIPELINE_MAX_WORKERS, BG_MATCH_K_NEIGHBORS,
        BG_MATCH_STAT_NCLIP, BG_MATCH_STAT_LSIGMA,
        BG_MATCH_STAT_USIGMA, BG_MATCH_STAT_BINWIDTH,
    )
except ImportError:
    PIPELINE_MAX_WORKERS = 3
    BG_MATCH_K_NEIGHBORS = 20
    BG_MATCH_STAT_NCLIP = 5
    BG_MATCH_STAT_LSIGMA = 4.0
    BG_MATCH_STAT_USIGMA = 4.0
    BG_MATCH_STAT_BINWIDTH = 0.1

# 模組層級全域變數：在 Linux 的 fork 模式下，ProcessPoolExecutor 產生 worker
# process 時會直接複製 (copy-on-write) 目前的記憶體狀態，讓 worker 免費拿到
# 這份資料，不需要每個 worker、每個任務都重新 pickle 一份完整的影像陣列
# (那樣記憶體會在短時間內被乘上好幾倍，這台機器只有 11GB RAM 撐不住)。
_shared_slices = None

def _get_footprint(wcs_obj, shape):
    """計算 WCS 的邊界天空座標（相容 GWCS 與傳統 WCS）"""
    ny, nx = shape
    if hasattr(wcs_obj, 'calc_footprint'):
        return wcs_obj.calc_footprint(axes=shape)
    
    corners_x = [0, nx - 1, nx - 1, 0]
    corners_y = [0, 0, ny - 1, ny - 1]
    ra, dec = wcs_obj(corners_x, corners_y)
    return np.column_stack((ra, dec))

def _bbox_overlap_area(footprint_A, footprint_B):
    """
    粗估兩個切片 bounding box 的重疊「面積」，用來排序候選配對的優先順序。
    NIRCam 切成 4 個 amp 之後每片都是細長條，中心點距離對細長形狀來說是失真的
    「最近」指標 (同一張曝光切出來的相鄰 amp 中心點很近但完全不重疊；沿長邊
    方向 dither 開的兩片中心點可能不近但重疊面積其實很大)。直接比較 bounding
    box 交集面積不受形狀影響，兩者都測得準。
    """
    min_ra_A, max_ra_A, min_dec_A, max_dec_A = footprint_A
    min_ra_B, max_ra_B, min_dec_B, max_dec_B = footprint_B
    ra_overlap = min(max_ra_A, max_ra_B) - max(min_ra_A, min_ra_B)
    dec_overlap = min(max_dec_A, max_dec_B) - max(min_dec_A, min_dec_B)
    if ra_overlap <= 0 or dec_overlap <= 0:
        return 0.0
    return ra_overlap * dec_overlap


class _UnionFind:
    """輕量 Union-Find，只用來檢查/修補配對圖的連通性"""
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[ra] = rb
        return True


def _select_matching_edges(n_slices, footprints, k_neighbors):
    """
    從所有幾何上真的可能重疊的配對裡，挑出真正要送去做 reproject_interp 比對
    的邊，取代原本「兩兩全配對」的 O(n^2)：

    1. 先算出所有 bounding box 真的有交集的配對，順便算交集面積 (純算術，
       不含 reproject_interp，即使 n 很大也很快)。
    2. 每個節點只留「交集面積最大」的前 k_neighbors 個鄰居 —— 面積大代表
       重疊像素多，估出來的背景差值本來就比較穩，優先保留這些。
    3. 用類似 Kruskal 的做法檢查整個圖是否連通：按面積由大到小掃過全部候選
       配對，只要能連接兩個原本不連通的節點就加進來。這保證了就算 K 選得
       比較小、把某個節點的所有 top-K 鄰居都切在同一群裡，也不會出現跟其他
       部分完全沒有背景約束的孤島 (那樣拼接處會出現明顯的亮度斷層)。
    """
    all_candidates = []  # (area, i, j)
    for i in range(n_slices):
        for j in range(i + 1, n_slices):
            area = _bbox_overlap_area(footprints[i], footprints[j])
            if area > 0:
                all_candidates.append((area, i, j))

    per_node = [[] for _ in range(n_slices)]
    for area, i, j in all_candidates:
        per_node[i].append((area, j))
        per_node[j].append((area, i))

    uf = _UnionFind(n_slices)
    selected = set()
    for i in range(n_slices):
        neighbors = sorted(per_node[i], key=lambda x: -x[0])[:k_neighbors]
        for area, j in neighbors:
            pair = (min(i, j), max(i, j))
            if pair not in selected:
                selected.add(pair)
                uf.union(i, j)

    # 連通性修補：按面積由大到小補邊，只補「真的能連接兩個不同群」的邊
    n_bridge = 0
    for area, i, j in sorted(all_candidates, key=lambda x: -x[0]):
        if uf.find(i) != uf.find(j):
            uf.union(i, j)
            pair = (min(i, j), max(i, j))
            if pair not in selected:
                selected.add(pair)
                n_bridge += 1

    return selected, len(all_candidates), n_bridge


def _robust_mode(arr, nclip=None, lsig=None, usig=None, binwidth=None):
    """
    仿官方 jwst.skymatch 預設統計量 (stsci.imagestats 的 mode)：先做 nclip
    輪 sigma-clipping 收斂出 mean/std，binwidth 用「收斂後的 std」換算成
    實際 bin 寬度，min/max 則用原始未裁切陣列的全範圍去建直方圖 (跟官方
    C 實作一致：clip 只用來決定 bin 寬度，直方圖統計仍吃全部像素)，取峰值
    bin 後用左右鄰居的高度差做拋物線內插，得到次 bin 解析度的眾數估計。

    跟原本的 median/3σ/3輪 相比：在 F277W 上實測比較過 (compare_bg_stat.py)，
    重疊區只要混進一點瀰漫星光/星團光暈，median 就會被拖著偏移，mode
    (直方圖峰值) 咬住真正的天空底噪比較準——281 組真實重疊配對裡最小平方
    解出後的自洽殘差從 0.0956 降到 0.0725 (低 24%)。
    """
    nclip = BG_MATCH_STAT_NCLIP if nclip is None else nclip
    lsig = BG_MATCH_STAT_LSIGMA if lsig is None else lsig
    usig = BG_MATCH_STAT_USIGMA if usig is None else usig
    binwidth = BG_MATCH_STAT_BINWIDTH if binwidth is None else binwidth

    arr = arr[np.isfinite(arr)]
    if arr.size < 20:
        return float("nan")
    mean, std = float(np.mean(arr)), float(np.std(arr))
    lo, hi = float(arr.min()), float(arr.max())
    for _ in range(nclip):
        clipmin, clipmax = mean - lsig * std, mean + usig * std
        sel = (arr >= clipmin) & (arr <= clipmax)
        if sel.sum() < 20:
            break
        mean, std = float(arr[sel].mean()), float(arr[sel].std())
        if std <= 0:
            break

    hwidth = binwidth * std
    drange = hi - lo
    if hwidth <= 0 or drange <= 0 or hwidth > drange:
        return mean
    nbins = int(drange / hwidth) + 1
    dz = drange / (nbins - 1) if nbins > 1 else drange
    hist, _ = np.histogram(arr, bins=nbins, range=(lo, lo + dz * nbins))
    peak = int(np.argmax(hist))
    if peak == 0 or peak == nbins - 1:
        return lo + (peak + 0.5) * hwidth
    dh1, dh2 = float(hist[peak] - hist[peak - 1]), float(hist[peak] - hist[peak + 1])
    denom = dh1 + dh2
    frac = 0.5 * (dh1 - dh2) / denom if denom != 0 else 0.5
    return lo + (peak + frac) * hwidth


def _calc_overlap_diff(slice_A, slice_B):
    """
    計算切片 B 相對於 A 的純背景亮度差異 (B - A)。
    呼叫這個函式前，外層應該已經用預先算好的 bounding box 篩過一輪，
    這裡就不重複算 footprint 了 (footprint 只需要每張圖算一次，見
    equalize_backgrounds 裡的快取)。
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        array_B_projected, _ = reproject_interp(
            (slice_B['data'], slice_B['wcs']),
            slice_A['wcs'],
            shape_out=slice_A['data'].shape
        )

    overlap_mask = ~np.isnan(slice_A['data']) & ~np.isnan(array_B_projected)
    if np.sum(overlap_mask) < 100:
        return None

    # 提取重疊區的兩者差值
    diff_arr = array_B_projected[overlap_mask] - slice_A['data'][overlap_mask]

    # 用仿官方 skymatch 的 mode 統計量取代 median，理由見 _robust_mode 的說明
    return _robust_mode(diff_arr)

def _offsets_cache_path_for(tweakreg_files: list):
    """
    最終解出來的 offset 快取，跟中斷檢查點放在同一個目錄下。

    檔名帶上「這批輸入的檔名 + size + mtime_ns」雜湊。只用檔名不夠：self-blur
    會原地修改 tweakreg，TweakReg 重跑也會覆寫同名檔；內容變了就必須重算背景
    落差。offset cache 與 pair checkpoint 都綁同一份版本簽章，避免靜默沿用舊值。
    """
    if not tweakreg_files:
        return None
    signatures = _input_signatures(tweakreg_files)
    key = _signature_key(signatures)
    return Path(tweakreg_files[0]).parent / f"_bg_offsets_cache_{key}.json"


def _input_signatures(paths):
    """用檔名、大小與 mtime 辨識實際內容版本，避免同名覆寫後誤用舊快取。"""
    signatures = []
    for value in sorted(paths, key=lambda p: os.path.basename(p)):
        path = Path(value)
        stat = path.stat()
        signatures.append({
            'file': path.name,
            'size': stat.st_size,
            'mtime_ns': stat.st_mtime_ns,
        })
    return signatures


def _signature_key(signatures):
    encoded = json.dumps(signatures, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha1(encoded).hexdigest()[:12]


def _load_offsets_cache(cache_path, expected_signatures):
    """
    讀取上次已經成功解完的背景 offset。只有輸入簽章（檔名、大小、mtime）
    跟這次完全一致時才採用——Stage 3 若只在後續疊合失敗，可以省下重算；
    但同名檔內容更新時一定視為不同輸入。
    """
    if cache_path is None or not cache_path.exists():
        return None
    try:
        with open(cache_path, 'r') as f:
            data = json.load(f)
        # v1/v2 沒把實際檔案版本納入身分；同名 tweakreg 被 self-blur 或重跑覆寫
        # 後仍可能誤中舊快取。保留舊檔，但一律視為 cache miss。
        if data.get('schema_version') != 3:
            return None
        if data.get('input_signatures') != expected_signatures:
            return None
        return data
    except Exception:
        return None


def _save_offsets_cache(cache_path, input_signatures, filenames, offsets, diagnostics):
    if cache_path is None:
        return
    data = {
        'schema_version': 3,
        'input_signatures': input_signatures,
        'files': filenames,
        'offsets': {fn: float(o) for fn, o in zip(filenames, offsets)},
        'diagnostics': diagnostics,
    }
    tmp = cache_path.with_suffix(cache_path.suffix + '.tmp')
    with open(tmp, 'w') as f:
        json.dump(data, f, indent=2)
        f.write('\n')
    os.replace(tmp, cache_path)


def _checkpoint_path_for(tweakreg_files: list):
    """檢查點也綁定輸入版本；同名檔內容更新後不能沿用舊的 pair differences。"""
    if not tweakreg_files:
        return None
    key = _signature_key(_input_signatures(tweakreg_files))
    return Path(tweakreg_files[0]).parent / f"_bg_match_checkpoint_{key}.jsonl"


def _load_checkpoint(checkpoint_path):
    """
    讀取上次中斷前已經算完的配對結果。用「檔名」而不是數字 index 當 key —
    重跑時 glob 回來的檔案順序不保證跟上次一樣，用 index 對會兜錯，用檔名
    才能正確接續。逐行 JSON (JSONL) 格式，就算寫到一半被中斷，前面已經
    寫完的完整行還是讀得回來，不會整份檢查點作廢。
    """
    done = {}
    if checkpoint_path is None or not checkpoint_path.exists():
        return done
    with open(checkpoint_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done[(rec['i'], rec['j'])] = rec['diff']
            except Exception:
                continue  # 忽略寫到一半被中斷的壞行
    return done


def _append_checkpoint(checkpoint_path, fname_i, fname_j, diff):
    if checkpoint_path is None:
        return
    with open(checkpoint_path, 'a') as f:
        f.write(json.dumps({'i': fname_i, 'j': fname_j, 'diff': diff}) + '\n')


def _pairwise_diff_task(i, j):
    """
    🧵 平行處理單位：算單一配對 (i, j) 的背景差異。
    刻意不透過參數傳遞 slices，而是讀取 fork 繼承來的模組全域 _shared_slices，
    這樣才不會每個任務都重新 pickle 一份完整影像陣列。
    """
    diff = _calc_overlap_diff(_shared_slices[i], _shared_slices[j])
    return i, j, diff


def _solve_global_offsets(n_slices, match_records):
    """建立稀疏矩陣並用 LSQ 解出每個切片的絕對背景 Offset"""
    if n_slices < 1:
        raise ValueError("n_slices 必須大於 0")

    uf = _UnionFind(n_slices)
    for idx_A, idx_B, diff in match_records:
        if not np.isfinite(diff):
            raise RuntimeError(f"背景約束 ({idx_A}, {idx_B}) 不是有限值: {diff}")
        uf.union(idx_A, idx_B)
    component_sizes = {}
    for idx in range(n_slices):
        root = uf.find(idx)
        component_sizes[root] = component_sizes.get(root, 0) + 1
    if len(component_sizes) != 1:
        sizes = sorted(component_sizes.values(), reverse=True)
        raise RuntimeError(
            f"有效背景約束只形成 {len(sizes)} 個不連通群組（大小 {sizes}）；"
            "每個孤島的零點無法互相比較，拒絕產生任意 offsets"
        )

    n_matches = len(match_records)
    
    # 方程式: O_B - O_A = diff
    A = lil_matrix((n_matches + 1, n_slices))
    b = np.zeros(n_matches + 1)
    
    for row, (idx_A, idx_B, diff) in enumerate(match_records):
        A[row, idx_B] = 1
        A[row, idx_A] = -1
        b[row] = diff
        
    # 錨點約束：將第一張圖的 offset 設為 0，避免無限多組解
    A[n_matches, 0] = 1
    b[n_matches] = 0
    
    result = lsqr(A.tocsr(), b) # type: ignore
    return result[0]


def _solution_diagnostics(offsets, match_records, filenames):
    """建立可留存的殘差摘要，讓矩形接縫能反查到具體 tile/edge。"""
    offsets = np.asarray(offsets, dtype=float)
    residuals = np.array([
        (offsets[j] - offsets[i]) - float(diff)
        for i, j, diff in match_records
    ], dtype=float)
    degrees = np.zeros(len(filenames), dtype=int)
    for i, j, _ in match_records:
        degrees[i] += 1
        degrees[j] += 1

    if residuals.size:
        abs_residuals = np.abs(residuals)
        residual_summary = {
            'rms': float(np.sqrt(np.mean(residuals ** 2))),
            'abs_p50': float(np.percentile(abs_residuals, 50)),
            'abs_p95': float(np.percentile(abs_residuals, 95)),
            'abs_max': float(np.max(abs_residuals)),
        }
        worst_indices = np.argsort(abs_residuals)[-20:][::-1]
    else:
        residual_summary = {'rms': 0.0, 'abs_p50': 0.0, 'abs_p95': 0.0, 'abs_max': 0.0}
        worst_indices = []

    worst_edges = []
    for edge_idx in worst_indices:
        i, j, diff = match_records[int(edge_idx)]
        worst_edges.append({
            'file_a': filenames[i],
            'file_b': filenames[j],
            'measured_b_minus_a': float(diff),
            'solved_b_minus_a': float(offsets[j] - offsets[i]),
            'residual': float(residuals[edge_idx]),
        })

    return {
        'n_slices': len(filenames),
        'n_edges': len(match_records),
        'offset_min': float(np.min(offsets)),
        'offset_median': float(np.median(offsets)),
        'offset_max': float(np.max(offsets)),
        'degree_min': int(np.min(degrees)),
        'degree_median': float(np.median(degrees)),
        'degree_max': int(np.max(degrees)),
        'residual': residual_summary,
        'per_file': [
            {'file': name, 'offset': float(offset), 'degree': int(degree)}
            for name, offset, degree in zip(filenames, offsets, degrees)
        ],
        'worst_edges': worst_edges,
    }

def equalize_backgrounds(tweakreg_files: list) -> list:
    """
    💎 核心對外接口：讀取所有 _tweakreg.fits，圖論對齊背景，回傳調整後的 (data, wcs) 列表
    """
    print("    🧠 讀取已對齊的碎片並初始化圖論節點...")
    slices = []
    
    for f in tweakreg_files:
        with datamodels.open(f) as model:
            data = model.data.copy()
            dq = model.dq.copy()       # 🌟 新增：拿取 DQ 矩陣
            gwcs = model.meta.wcs
            
            # 🌟 攔截點：剔除宇宙射線與無效像素
            # DQ != 0 代表該像素有問題 (宇宙射線、壞點等)
            bad_pixels_mask = (dq != 0)
            data[bad_pixels_mask] = np.nan
            
            # 印出來看看我們揪出了多少宇宙射線 (確認這招有沒有效)
            # print(f"      - {os.path.basename(f)}: 擋下了 {np.sum(bad_pixels_mask)} 個壞點")
            
            slices.append({
                'file': os.path.basename(f),
                'data': data,
                'wcs': gwcs
            })
            
    n_slices = len(slices)
    if n_slices <= 1:
        print("    ⚠️ 切片數量小於或等於 1，跳過背景匹配。")
        return [(s['data'], s['wcs']) for s in slices]

    filenames = [s['file'] for s in slices]
    input_signatures = _input_signatures(tweakreg_files)
    offsets_cache_path = _offsets_cache_path_for(tweakreg_files)
    cached_solution = _load_offsets_cache(offsets_cache_path, input_signatures)
    # 兩個分支都可能用到，先算好路徑；沒進到配對分支的話底下就是單純的
    # 「檢查有沒有殘留的舊檢查點、有的話清掉」。
    checkpoint_path = _checkpoint_path_for(tweakreg_files)

    if cached_solution is not None:
        # 上次已經完整解出這批檔案的 offset 了 (只是後面疊合階段才失敗)，
        # 直接沿用，省掉整段配對 + reproject_interp + 求解，可能省下數小時。
        print(f"    💾 偵測到背景 offset 快取，檔案清單完全吻合，直接沿用、跳過重新配對。")
        offsets = np.array([cached_solution['offsets'][fn] for fn in filenames])
        diagnostics = cached_solution.get('diagnostics', {})
        if diagnostics:
            residual = diagnostics.get('residual', {})
            print(f"    📊 快取診斷：edge residual RMS={residual.get('rms', float('nan')):.6g}，"
                  f"P95={residual.get('abs_p95', float('nan')):.6g}，"
                  f"max={residual.get('abs_max', float('nan')):.6g}")
    else:
        # --- 🌟 快取每張圖的 footprint，避免原本 O(n^2) 次重複的 WCS 邊界計算 ---
        # (footprint 只跟這張圖自己的 WCS/尺寸有關，跟配對對象無關，每張圖只需要算一次)
        print(f"    📐 預先計算 {n_slices} 張圖各自的天空範圍 (footprint)...")
        footprints = []
        for s in slices:
            coord = _get_footprint(s['wcs'], s['data'].shape)
            footprints.append((
                np.min(coord[:, 0]), np.max(coord[:, 0]),
                np.min(coord[:, 1]), np.max(coord[:, 1]),
            ))

        # 不再兩兩全配對：每個節點只留「bounding box 重疊面積最大」的前 K 個鄰居，
        # 再用連通性檢查補足必要的橋接邊，避免整個 mosaic 被切成互相沒有背景
        # 約束的孤島。詳見 _select_matching_edges 的說明。
        k_neighbors = max(1, int(BG_MATCH_K_NEIGHBORS))
        candidate_pairs, n_full_candidates, n_bridge = _select_matching_edges(n_slices, footprints, k_neighbors)
        candidate_pairs = list(candidate_pairs)
        n_all_pairs = n_slices * (n_slices - 1) // 2
        print(f"    ✂️ 配對篩選：全配對 {n_all_pairs} 組 → bounding box 真的重疊的有 {n_full_candidates} 組 "
              f"→ 每節點取前 K={k_neighbors} 個最大重疊面積鄰居後剩 {len(candidate_pairs)} 組 "
              f"(其中 {n_bridge} 組是為了保證連通性額外補上的橋接邊)。")

        # --- 🌟 中斷檢查點：這步很花時間 (幾千組配對、每組都要 reproject_interp)，
        # 而這台機器常常無預警重開機。用檔名比對上次留下的檢查點，已經算過的
        # 配對直接沿用，不用重算；還沒算過的才丟給 worker。
        done_map = _load_checkpoint(checkpoint_path)

        match_records = []
        pairs_to_run = []
        for i, j in candidate_pairs:
            key = (slices[i]['file'], slices[j]['file'])
            if key in done_map:
                diff = done_map[key]
                if diff is not None and np.isfinite(diff):
                    match_records.append((i, j, diff))
            else:
                pairs_to_run.append((i, j))

        if done_map:
            print(f"    💾 偵測到中斷檢查點：{len(candidate_pairs) - len(pairs_to_run)} 組已算過、直接沿用，"
                  f"剩下 {len(pairs_to_run)} 組要算。")

        print(f"    🔍 平行計算 {len(pairs_to_run)} 組交集的背景落差...")
        global _shared_slices
        _shared_slices = slices  # 讓等一下 fork 出去的 worker 直接繼承這份資料

        n_workers = max(1, int(PIPELINE_MAX_WORKERS))
        try:
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = {executor.submit(_pairwise_diff_task, i, j): (i, j) for i, j in pairs_to_run}
                with tqdm(total=len(pairs_to_run), desc="    [背景交集計算]", leave=False) as pbar:
                    for future in as_completed(futures):
                        i, j = futures[future]
                        try:
                            _, _, diff = future.result()
                            if diff is not None and np.isfinite(diff):
                                match_records.append((i, j, diff))
                            _append_checkpoint(checkpoint_path, slices[i]['file'], slices[j]['file'], diff)
                        except Exception as e:
                            print(f"    ⚠️ 配對 ({i},{j}) 計算失敗: {e}")
                        pbar.update(1)
        finally:
            _shared_slices = None  # 釋放參考，讓記憶體可以被回收

        print(f"    ⚖️ 成功建立 {len(match_records)} 個有效邊界約束，求解全局最小平方法...")
        offsets = _solve_global_offsets(n_slices, match_records)
        diagnostics = _solution_diagnostics(offsets, match_records, filenames)
        residual = diagnostics['residual']
        print(f"    📊 解算診斷：edge residual RMS={residual['rms']:.6g}，"
              f"P95={residual['abs_p95']:.6g}，max={residual['abs_max']:.6g}；"
              f"offset 範圍 [{diagnostics['offset_min']:.6g}, "
              f"{diagnostics['offset_max']:.6g}]")
        _save_offsets_cache(
            offsets_cache_path, input_signatures, filenames, offsets, diagnostics
        )

    print("    ✨ 套用背景 Offset 修正...")
    # 🌟 一邊做一邊把原始那份放掉：扣掉 offset 會產生一份新陣列，如果做完整輪
    # 才讓 slices 離開作用域，這中間就會同時存在「原始」與「校正後」兩整份
    # 全解析度影像。768 張 NIRCam amp 切片的規模下，那個瞬間峰值足以把這台
    # 11GB 的機器逼到只剩幾百 MB 可用，接著整個 Stage 3 都在 swap 上爬。
    equalized_data = []
    for idx, slc in enumerate(slices):
        equalized_data.append((slc['data'] - offsets[idx], slc['wcs']))
        slc['data'] = None

    # 這次順利跑完了，檢查點就不需要了，清掉避免跟下次的批次搞混。
    if checkpoint_path is not None and checkpoint_path.exists():
        checkpoint_path.unlink()

    print("    ✅ 全域背景拉平完畢！")
    return equalized_data
