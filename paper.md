# 從 MI 到 CMIF 到 Cross-Sim-NGF 的演算法演化邏輯

> **核心主軸**：這條技術演化脈絡，本質上是一場**「為了將多模態全域影像對位徹底向量化、榨乾 GPU 算力，而一步步用數學上的『線性可分離性』交換『統計自由度』」**的過程。

---

## 1. 第一階段：傳統空間域 MI（Mutual Information）

* **核心邏輯**：不對兩張影像的灰階關係做任何函數假設，直接統計重疊區域的 2D 聯合直方圖，利用資訊熵衡量「知道影像 $A$ 的灰階能降低多少影像 $B$ 的不確定性」：
  $$I(A, B) = H(A) + H(B) - H(A, B)$$
* **解決了什麼**：完美克服 CT/MRI 等高度非線性、甚至反相的灰階映射差異。
* **卡死的瓶頸**：
  1. **搜尋瓶頸**：MI 目標函數充滿局部極值（Local Optima），走梯度下降只要初始位移稍大就會對歪；若改用全域窮舉，每個位移都要重掃一次整張影像建直方圖，計算量呈平方爆炸。
  2. **硬體瓶頸**：在 GPU 上建直方圖屬於不規則的 Scatter 寫入，會引發嚴重的 `atomicAdd` 碰撞與 Shared Memory 爭用，難以發揮 GPU 吞吐量。

---

## 2. 第二階段：CMIF（Cross-Mutual Information Function, 2022）

* **論文出處**：Öfverstedt et al., *Fast computation of mutual information in the frequency domain with applications to global multimodal image alignment*, Pattern Recognition Letters (2022) / arXiv:2106.14699。
* **核心邏輯（數學重寫）**：
  1. 透過 mini-batch k-means 將影像灰階量化為 $K$ 個離散群組，並拆解為 $K$ 張二值指示圖（Level-sets）。
  2. 將任意平移 $\chi$ 下的聯合直方圖格子計數，轉寫為對應二值圖的互相關（Cross-Correlation）：
     $$h_{AB}(a, b; \chi) = (L_a \star L_b)(\chi)$$
  3. 透過 FFT 卷積定理，一次算出所有離散平移位置的精確聯合與邊際直方圖，進而組裝出全域 MI 分數圖（CMIF）。
* **解決了什麼**：
  1. **全域性**：從局部最佳化升級為數學上完全精確的**全域窮舉搜尋**，徹底免疫初始位置偏差。
  2. **硬體親和度**：徹底消滅 `atomicAdd`，將運算轉為高度規則的 cuFFT。
* **引入的新瓶頸（$O(K^2)$ IFFT 牆）**：
  熵公式中的 $h \log h$ 屬於**非線性運算**，無法在頻域把不同 bin 的結果加總後再反轉換，必須對每一對 $(a, b)$ 獨立執行一次 IFFT。這導致 IFFT 次數隨 bin 數呈現 **$O(K^2)$ 爆炸**（例如 16 bins 需要 256 次 IFFT），不僅造成 VRAM 與 DRAM 頻寬瓶頸，還會產生海量 `logf()`（SFU）運算；為了壓低 $K$，又被迫先做聚類量化，增加前處理成本。

---

## 3. 第三階段：Cross-Sim-NGF（Normalized Gradient Fields, 2022）

* **論文出處**：Öfverstedt et al., *Fast Computation of Normalized Gradient Fields in the Frequency Domain*, WBIR 2022 / arXiv:2110.10156。
* **核心邏輯（指標降維）**：
  放棄「灰階統計分佈」，改用**「局部邊緣梯度方向是否平行或反平行」**作為多模態不變性的來源。將正規化梯度向量定義為 $\vec{n} = \nabla I / \sqrt{\|\nabla I\|^2 + \epsilon^2}$，其 2D 平方內積可展開為 3 個可分離的多項式乘積項：
  $$(\vec{n}_A \cdot \vec{n}_B)^2 = (n_{Ax}^2)(n_{Bx}^2) + (n_{Ay}^2)(n_{By}^2) + 2(n_{Ax}n_{Ay})(n_{Bx}n_{By})$$
  由於傅立葉反轉換具備**線性可加性**，所有通道的頻域共軛乘積可以直接在頻域相加，最後**只需執行 1 次 IFFT**：
  $$\text{Num}(\chi) = \mathcal{F}^{-1}\Big(\hat{F}_{A,xx}^* \odot \hat{F}_{B,xx} + \hat{F}_{A,yy}^* \odot \hat{F}_{B,yy} + 2\hat{F}_{A,xy}^* \odot \hat{F}_{B,xy}\Big)$$
* **解決了什麼**：
  IFFT 次數從 $O(K^2)$ 暴降至常數級 **$O(1)$**（2D 僅需 1～2 次，3D 僅需 2 次）。不需要灰階量化、不需要 `logf()`，VRAM 與記憶體流量直接下降 1～2 個數量級，整體工作集甚至能駐留於現代 GPU 的 L2 Cache 中。
* **付出的新代價**：
  微分本質上是高通濾波器。放棄平坦區域的統計資訊後，演算法對**高雜訊（如低劑量 CT、超音波/OCT 斑點雜訊）、缺乏銳利邊緣的模糊模態、微小未校正旋轉、以及正規化常數 $\epsilon$** 更加敏感，且原生只輸出整數像素位移。

---

## 4. 三階段核心規格與 GPU 瓶頸總表

*(註：cuFFT 數據以單組 256×256 2D 影像、Zero-padding 至 512×512 FP32 為基準)*

| 演化維度 | 傳統 MI（空間域） | CMIF（2022） | Cross-Sim-NGF（2022） |
|---|---|---|---|
| **多模態不變性來源** | 灰階聯合機率分佈（統計） | 灰階聯合機率分佈（量化統計） | 局部邊緣梯度方向（幾何） |
| **搜尋機制** | 局部迭代最佳化 | 全域頻域窮舉 | 全域頻域窮舉 |
| **頻域線性可合併性** | 不適用 | 否（$h \log h$ 非線性） | **是**（內積展開具備線性） |
| **IFFT 次數複雜度** | — | $O(K^2)$（16 bins = 256 次） | **$O(1)$**（2D 固定 1～2 次） |
| **總 FFT 次數（2D 參考）** | — | 80～99 次（8 bins） / 288～323 次（16 bins） | **7～10 次** |
| **主要 GPU 瓶頸** | Atomic 碰撞、Shared Memory | DRAM 頻寬、VRAM、SFU (`logf`) | 極輕量（接近 L2 Cache 駐留） |
| **最大弱點** | 易卡局部最佳解、大位移失效 | 高 bin 數與高解析度下算力崩潰 | 高雜訊、無銳利邊緣時易掉精度 |

---

## 5. 後續演進與實務落地策略

看清這條演化脈絡後，2022 年之後的技術發展與工程落地自然分成了兩條主流路線：

1. **保留「頻域線性合併 + 單次 IFFT」高速骨架，升級前端特徵**
   將脆弱的一階梯度（NGF）替換為更抗雜訊、抗非線性灰階的密集結構描述符，例如：
   * **SFOC (2022)**：結合多尺度一階與二階可調方向導數。
   * **MAGD (2023)**：多方向各向異性高斯導數，沿邊緣平滑雜訊、垂直邊緣保持銳利。
   * **輕量深度模態統一特徵 + FFT**：先用輕量神經網路將跨模態影像映射到共同特徵空間，再接 FFT 互相關解全域平移。
2. **Coarse-to-Fine 混合對位管線（工程最推薦）**
   * **粗對位（Coarse）**：使用 **Cross-Sim-NGF** 跑 cuFFT（搭配輕微高斯平滑與動態 $\epsilon$），在毫秒級時間內解決大範圍全域平移，將誤差鎖定在 1～2 pixel 內。
   * **精對位（Fine）**：若影像乾淨，對 FFT 峰值周圍 $3 \times 3$ 網格做 2D 二次拋物線擬合取回次像素精度；若影像雜訊大或存在邊緣偏移，則在粗對位座標周圍極小窗口（如 $\pm 2$ px）切回**傳統空間域 MI** 做精修。

---

## 6. 參考資源與官方開源連結

* **Cross-Sim-NGF 官方實作（PyTorch）**：[https://github.com/MIDA-group/cross_sim_ngf](https://github.com/MIDA-group/cross_sim_ngf)
* **Cross-Sim-NGF 論文預印本**：[https://arxiv.org/abs/2110.10156](https://arxiv.org/abs/2110.10156)
* **CMIF 官方實作（PyTorch）**：[https://github.com/MIDA-group/globalign](https://github.com/MIDA-group/globalign)
* **CMIF 論文預印本**：[https://arxiv.org/abs/2106.14699](https://arxiv.org/abs/2106.14699)
