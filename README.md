## 水稻病蟲害徵狀影像之多標籤智能判釋模型開發  
Development of a Multi-Label Intelligent Interpretation Model for Rice Pest and Disease Symptom Images

#### 計畫目的：
蒐集臺灣常見水稻病蟲害之田間影像資料，並根據遷移學習之方法微調 ConvNeXtV2 以及 MobileNetV4 等卷積神經網路，  
評估微調模型在多標籤影像分類任務的辨識效能。

#### 材料與方法：

* **影像資料標註**：
    * 影像來源：
        * [水稻營養，病蟲害徵狀影像資料集](https://ark.nchc.org.tw/zh_TW/dataset/smarter_04_r14088_0_rice_20230118_img1_123456)之水稻蟲害徵狀影像與病害徵狀影像
        * 農業部農業試驗所 (TARI) 於 2026 年 5 月於田間所拍攝之病蟲害影像
    * 影像標註資料：於 [Roboflow](https://roboflow.com/) 平臺進行影像標註作業，使用 [Roboflow](https://roboflow.com/) 所提供的 [SAM](https://arxiv.org/pdf/2304.02643) 模型分割病蟲害的實際區域  
      ，再根據 [Roboflow](https://roboflow.com/) 所提供之輸出格式 [Multiclass Classification CSV](https://roboflow.com/formats/multiclass-classification-csv)  產生多標籤資料。
        * [影像標註資料集](https://universe.roboflow.com/tars-shintai-project-rice-diseases-and-pests/rice-diseases-pests)
    * 影像標籤資訊：[class_mapping.xlsx](https://github.com/liao-habbit/Rice_Diseases_and_Pest_MLCmodel/blob/main/class_mapping.xlsx)
* **卷積神經網路**：
    * 論文：
        * [ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders](https://arxiv.org/abs/2301.00808) 
        * [MobileNetV4 -- Universal Models for the Mobile Ecosystem](https://arxiv.org/abs/2404.10518)
    * 預訓練權重
        * [convnextv2_tiny.fcmae_ft_in22k_in1k](https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in22k_in1k)
        * [mobilenetv4_conv_medium.e500_r224_in1k](https://huggingface.co/timm/mobilenetv4_conv_medium.e500_r224_in1k)
* **微調方法**：
    1. 線性探針 (linear probing): 僅微調分類器的模型權重
    2. 微調 (fine-tuning): 微調所有層的模型權重
    3. 以貝氏最佳化 ([Bayesian optimization](https://arxiv.org/pdf/1807.02811)) 決定**卷積區塊 (block)** 是否進行微調
    
    **上述方法皆使用貝氏最佳化尋找模型的訓練超參數，例如：學習率、批次大小以及正則化大小，每一個方法皆產生 50 個模型，並以辨識效能最高者進行方法間的效能比較，抽樣過程的種子碼設定為 42。**
    

    | 超參數 | 搜尋範圍 | 尺度 |
    | -------- | -------- | -------- |
    | 區塊 |  $[False, True]$  |  |
    | 學習率     | $[10^{-6}, 10^{-1}]$     | $\log$     |
    | 批次大小     | $[8, 16,32, 64]$     |      |
    | 正則化大小     | $[10^{-5}, 10^{-1}]$     |$\log$      |
    
    **訓練終止條件：**
    1. **連續 10 個訓練週期 (Epoch) 辨識效能沒有提升**
    2. **訓練 5 個模型後，每一個模型至少先訓練 10 個週期，之後若各週期的訓練效能未達已訓練模型的中位數，則訓練立即中止** 
* **資料集的拆分比例**： 訓練集 / 驗證集 / 測試集 = 70% / 20% / 10% 
* **影像轉換處理**：
    * 訓練集： 影像長寬縮放至 224 x 224、水平翻轉、隨機旋轉 ( $\pm 10^o$ )、色彩抖動 (亮度、對比、飽和度皆為 0.2)
    * 驗證集與測試集：影像長寬縮放至 224 x 224

* **影像增強處理**：
    * 對照組：僅有影像轉換處理
    * 裁切背景：將影像轉換至 HSV 並使用 K-means 方法分割影像，設置 K = 2，選擇不含葉片的遮罩進行訓練
    * 多尺度：根據物件框面積與裁切面積的相對比例，設置三種區間對應特寫、近照與遠照。並從區間當中隨機選取比例，與原始資料集合併並進行訓練
        * 特寫： $(0.05, 0.10)$
        * 近照： $(0.02, 0.05)$
        * 遠照： $(0.01, 0.02)$
      
    ![螢幕擷取畫面 (141)](https://github.com/liao-habbit/Rice_Diseases_and_Pest_MLCmodel/blob/main/example/%E8%9E%A2%E5%B9%95%E6%93%B7%E5%8F%96%E7%95%AB%E9%9D%A2%20(141).png)

* **執行程式碼所需要的依賴套件**：位於專案目錄的 [requirements.txt](https://github.com/liao-habbit/Rice_Diseases_and_Pest_MLCmodel/blob/main/requirements.txt)
    * 使用方式：
        ```
        git clone Rice_Diseases_and_Pest_MLCmodel.git
        cd Rice_Diseases_and_Pest_MLCmodel
        python -m pip install -r requirements.txt
        ```
* **評估模型辨識效能的指標**
    * $\text{Precision}_i$ ： $\frac{TP_i}{TP_i+FP_i}, i = 1,2,...,n$，表示模型正確辨識的比率。
    * $\text{Recall}_i$ ： $\frac{TP_i}{TP_i+FN_i}, i = 1,2,...,n$，表示病蟲害被模型辨認的比率。
    * $\text{F1-Score}_i$ ： $\frac{2~\text{Precision}_i \cdot \text{Recall}_i}{\text{Precision}_i + \text{Recall}_i}$，為 $\text{Precision}_i$ 與 $\text{Recall}_i$ 的調和平均值。
    * $\text{Macro-F1}$ ： $\frac{\sum^{n}_{i=1}{\text{F1-Score}_i}}{n}$， $n$ 為類別數，此指標用於平均所有類別的 $\text{F1-Score}_i$ 。
  
    所有指標的範圍皆落在 $[0,1]$ 之間，數值越接近 $1$ 表示模型的辨識效能越好。

* **評估模型辨識效能的視覺化方法**
    * [tSNE](https://www.jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf)
    * [Grad-CAM](https://arxiv.org/abs/1610.02391)

#### 實驗結果
