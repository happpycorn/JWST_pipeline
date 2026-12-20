# N159 研究來源與實測

[重建指南](../N159.md) · [處理紀錄](PROCESSING.md)

這份索引記錄與本案決策相關的來源、它們支持的結論，以及我們自行做的取捨。參數和實測數字以本機記錄為準。

## 拼接與取樣

- [Spitzer SAGE 調查](https://irsa.ipac.caltech.edu/data/SPITZER/SAGE/overview.html)、[IRAC 影像目錄](https://irsa.ipac.caltech.edu/data/SPITZER/SAGE/images/irac/v2.1_1.2x1.2_0.6_mosaics/)、[資料集 DOI](https://doi.org/10.26131/IRSA404)。第 13 版使用 LMC tile 22 的 IRAC 4.5 μm，原陣列 x[4100,5300)、y[2200,3400)。經 WCS 配準、平滑至約 6 角秒，在 3711 個樣點比較 F470N 大尺度排序。Spearman 相關由 0.712 升至 0.962。外部影像沒有混入成圖，也未用來設定絕對零點或修 F212N。
- [STScI 的 NIRCam PSF 文件](https://jwst-docs.stsci.edu/jwst-near-infrared-camera/nircam-performance/nircam-point-spread-functions) 提供各濾鏡的模擬與實測核心寬度、取樣及方向。不同波長在相同顯示尺度下的星心大小本來就可能不同。短波約 0.031 角秒／像素，長波約 0.063。一起投影到較細網格時要保留原解析力的限制。
- [MAST 波前檔 R2024112102-NRCA3_FP1-1.fits](https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/R2024112102-NRCA3_FP1-1.fits)。38 使用 STPSF 2.2.0、短波 NRCA1、長波 NRCA5、中心場點、七波長與二倍取樣。波前量測和首張樣本相差約 0.463 天。本機 pysiaf 當時提示 PRD 073／075 差異。40 的寬場外翼用同一組波前近似，沒有逐曝光逐場點求解。

## 亮度與色彩

- [GHS 公開公式](https://www.ghsastro.co.uk/doc/tools/GeneralizedHyperbolicStretch/GeneralizedHyperbolicStretch.html) 提供曲線家族。實作在 53D 的 `recipe/process.py`。調整的停止條件是全景暗處雜訊可接受、亮核仍有對比、薄雲交界不被壓死。
- [Siril HDR Multiscale 原始程式](https://gitlab.com/free-astro/siril-scripts/-/blob/main/processing/HDR_multiscale.py)。42 的 S 測試沿用當時 1.0.2 的五層、Compression 1.5、Mask Gamma 5，以中性 RGB 樣本核對。最後採用 H 自製大尺度壓縮、L 圓形局部直方圖與 D 連續暗雲增強。沒有執行 PixInsight HDRMT、DarkStructureEnhance 或 BlurXTerminator。不要將比較用的相似演算法記成使用了對方產品。
- [NASA 的 Webb 彩色影像製作介紹](https://science.nasa.gov/mission/webb/science-overview/science-explainers/how-are-webbs-full-color-images-made/) 說明分濾鏡拉伸、配準、上色和人工排查殘像。這次用分量和色差控制藝術配色。
- [Warren Keller 的 NGC 3132 示範](https://c01.purpledshub.com/bbcskyatnight/2022/10/20/processing-making-your-own-images-from-jwst-data/) 可對照 PixInsight 的通道合成、直方圖拉伸、SCNR 和局部保護。N159 選擇在固定亮度下調整偏綠色差，避免暖金色一併消失。

## 大星應該怎麼看

- [NASA 的繞射圖解](https://science.nasa.gov/asset/webb/webbs-diffraction-spikes/) 和 [ESA/Webb FAQ](https://esawebb.org/about/faq/) 解釋六道主芒與兩道較弱芒。光學圖樣會出現明暗交替。此案要求柔光主曲線由內向外衰減、細芒筆直，是顯示偏好。
- [蜘蛛星雲的金色亮星](https://science.nasa.gov/asset/webb/tarantula-nebula-nircam-image/) 可看亮星與周圍星團的層次。[哈伯 V 372 Orionis](https://esahubble.org/images/potw2304a/) 可看十字芒的根部和亮度落差。可借用過渡手法，保留 JWST 自己的軸向。
- [Siril Synthetic Stars](https://siril.org/tutorials/synthetic-stars/) 展示如何以 Gaussian、Moffat 及未截白外圍重建星核。參考教學列出的限制包括無法直接合成繞射芒。[NightPhotons](https://www.nightphotons.com/guides/star-addition/) 提供分開拉伸和重組的做法。[StarSpikes Pro](https://www.prodigitalsoftware.com/StarSpikesPro1Help.html) 把長度、銳利度和柔光分開調。這些啟發試片設計，55 的模型與 Screen 合成為本案自製。
- [ESA/Webb 的 N159 廣角成圖](https://esawebb.org/images/potm2610b/) 與本案同屬 Proposal 5114。署名 ESA/Webb, NASA & CSA, E. Sabbi, M. Zamani (ESA/Webb)。Acknowledgement: M. H. Özsaraç。[使用條款](https://esawebb.org/copyright/) 和 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。舊比較頁有裁切、旋轉和尺度對位。只取相同恆星的視覺尺度作比較，沒有複製官方配色、星芒或像素進入 55。

### 從偏好變成量測

在 `53_Star_Study/Stars.html` 裡，對齊了 795 組特徵點。先看 53D 中央黃星，距星心 20 px 時約剩 24% 局部亮度反差。同一顆在 ESA 成圖約有 67%。兩者星心都接近白色。這指向亮心外的過渡。官方圖上的寬芒與斑點不符合這次美感，所以採用自己的 V2 藍白大星作參考。

下表統一取 `54_N159_StarTrials/profiles.csv`。半反差半徑用圓周亮度中位數計算，以 120–180 px 估背景，峰值扣背景後視為 100%。54 與先前研究頁的取心、取樣及檔案格式有小差異。

| 單星試片 | 黃星半徑 px | 黃星 20 px 反差 | 藍白星半徑 px | 藍白星 20 px 反差 |
|---|---:|---:|---:|---:|
| V6 | 13.9 | 24.3% | 15.3 | 26.4% |
| Simple V2 | 9.9 | 15.4% | 28.3 | 69.0% |
| 54F | 24.4 | 59.7% | 27.4 | 67.3% |
| 54G | 22.7 | 55.2% | 25.0 | 60.4% |

F 讓中央黃星具備大星的層次，同時保有接近 V2 的藍白星光感。這些半徑來自已拉伸的合成視覺，受鄰星、色調、白點和背景影響。請勿拿來推算天體的實際大小或儀器 FWHM。
