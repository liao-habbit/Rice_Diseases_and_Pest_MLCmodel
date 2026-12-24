## 水稻病蟲害徵狀影像之多標籤智能判釋模型開發    Development of a Multi-Label Intelligent Interpretation Model for Rice Pest and Disease Symptom Images

### 計畫目的：蒐集臺灣常見水稻病蟲害之田間影像資料，並根據遷移學習之方法微調 ConvNeXtV2 以及 MobileNetV4 等卷積神經網路，評估微調模型在多標籤影像分類任務的辨識效能

### 材料與方法

* **影像資料標註**：
    * 影像來源：
        * [水稻營養，病蟲害徵狀影像資料集](https://ark.nchc.org.tw/zh_TW/dataset/smarter_04_r14088_0_rice_20230118_img1_123456)之水稻蟲害徵狀影像與病害徵狀影像
        * 農業部農業試驗所 (TARI) 於 2026 年 5 月於田間所拍攝之病蟲害影像
    * 影像標註資料：於 [Roboflow](https://roboflow.com/) 平臺進行影像標註作業，使用 [Roboflow](https://roboflow.com/) 所提供的 [SAM](https://arxiv.org/pdf/2304.02643) 模型分割病蟲害的實際區域，再根據 [Roboflow](https://roboflow.com/) 所提供之輸出格式 [Multiclass Classification CSV](https://roboflow.com/formats/multiclass-classification-csv)  產生多標籤資料。
        * [影像標註資料集](https://universe.roboflow.com/tars-shintai-project-rice-diseases-and-pests/rice-diseases-pests)
    * 影像標籤資訊：[class_mapping.xlsx](https://)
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
    | 區塊 | $[$ False, True $]$ |  |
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

* **影像增強處理**：以最佳的微調方法所訓練出的微調模型，比較下列處理
    * 對照組：僅有影像轉換處理
    * 多尺度：根據物件框面積與裁切面積的相對比例，設置三種區間對應特寫、近照與遠照。並從區間當中隨機選取比例，與原始資料集合併並進行訓練
        * 特寫： $(0.05, 0.10)$
        * 近照： $(0.02, 0.05)$
        * 遠照： $(0.01, 0.02)$
      
    ![螢幕擷取畫面 (141)](https://github.com/liao-habbit/Rice_Diseases_and_Pest_MLCmodel/blob/main/example/%E8%9E%A2%E5%B9%95%E6%93%B7%E5%8F%96%E7%95%AB%E9%9D%A2%20(141).png)

* **執行程式碼所需要的依賴套件**：位於專案目錄的 [requirements.txt]([https://](https://github.com/liao-habbit/Rice_Diseases_and_Pest_MLCmodel/blob/main/requirements.txt))
    * 使用方式：
        ```
        git clone Rice_Diseases_and_Pest_MLCmodel.git
        cd Rice_Diseases_and_Pest_MLCmodel
        python -m pip install -r requirements.txt
        ```
* **評估模型辨識效能的指標**
    * $\text{Macro-Precision}$ ： $\frac{\sum^{n}_{i=1}\frac{TP_i}{TP_i+FP_i}}{n}$，為模型正確辨識各類病蟲害的平均精確率。
    * $\text{Macro-Recall}$ ： $\frac{\sum^{n}_{i=1}\frac{TP_i}{TP_i+FN_i}}{n}$，為病蟲害確實被模型辨認出的平均召回率。
    * $\text{Macro-F1}$ ： $\frac{\sum^{n}_{i=1}{\text{F1-Score}_i}}{n}$， $n$ 為類別數，此指標用於平均所有類別的 F1-Score。
    所有指標的範圍皆落在 $[0,1]$ 之間，數值越接近 $1$ 表示模型的辨識效能越好。

* **評估模型辨識效能的視覺化方法**
    * [tSNE: Visualizing Data using t-SNE
](https://www.jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf)
    * [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391)

### 實驗結果
#### 微調方法
* **微調模型在測試集上的辨識效能**

    |   預訓練模型    | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;微調方法&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Macro-Precision | Macro-Recall | Macro-F1  |
    |:---------------:|:--------------------------------------------------------------------------------:|:---------------:|:------------:|:---------:|
    |   ConvNeXtV2    |                                  linear probing                                  |      0.652      |    0.800     |   0.694   |
    | **ConvNeXtV2**  |                                    **block**                                     |    **0.872**    |  **0.809**   | **0.805** |
    |   ConvNeXtV2    |                                   fine-tuning                                    |      0.691      |    0.784     |   0.692   |
    |   MobileNetV4   |                                  linear probing                                  |      0.551      |    0.792     |   0.624   |
    | **MobileNetV4** |                                    **block**                                     |    **0.771**    |  **0.729**   | **0.706** |
    |   MobileNetV4   |                                   fine-tuning                                    |      0.472      |    0.685     |   0.532      |

    1. 以貝氏最佳化微調特定的卷積區塊，相較線性探針與微調的方法，在 ConvNeXtV2 與 MobileNetV4 等預訓練模型皆具有較高的 Macro-F1，分別為 0.805 與 0.706。
    2. 在相同的預訓練模型下，微調卷積區塊也有較佳的 Macro-Precision，表示模型誤判病蟲害為正例的機率較小。 
    
    
* **以貝氏最佳化微調 ConvNeXtV2 後，模型於各個病蟲害的辨識效能**
    |     病蟲害     | Precision | Recall | F1-score | 測試集正樣本數 |
    |:--------------:|:---------:|:------:|:--------:|:------------:|
    | 褐飛蝨(危害狀) |   1.000   | 1.000  |  1.000   |      2       |
    |  褐飛蝨(蟲體)  |   1.000   | 1.000  |  1.000   |      2       |
    |      白穗      |   0.980   | 1.000  |  0.990   |      96      |
    |     象鼻蟲     |   0.972   | 0.986  |  0.979   |      71      |
    |  象鼻蟲(蟲卵)  |   1.000   | 1.000  |  1.000   |      2       |
    |    白葉枯病    |   0.941   | 1.000  |  0.970   |      16      |
    |   胡麻葉枯病   |   0.600   | 0.600  |  0.600   |      5       |
    |    葉稻熱病    |   0.906   | 0.991  |  0.946   |     107      |
    |  捲葉蟲(食痕)  |   0.779   | 0.811  |  0.795   |      74      |
    |  捲葉蟲(縱苞)  |   0.400   | 0.250  |  0.308   |      8       |
    |     紋枯病     |   0.952   | 0.909  |  0.930   |      22      |
    |     稻心蠅     |   0.931   | 0.964  |  0.947   |      56      |
    |     白尖病     |    nan    | 0.000  |  0.000   |      1       |

* **以貝氏最佳化微調 MobileNetV4 後，模型於各個病蟲害的辨識效能**
    |     病蟲害     | Precision | Recall | F1-score | 測試集正樣本數 |
    |:--------------:|:---------:|:------:|:--------:|:------------:|
    | 褐飛蝨(危害狀) |   1.000   | 1.000  |  1.000   |      2       |
    |  褐飛蝨(蟲體)  |   1.000   | 1.000  |  1.000   |      2       |
    |      白穗      |   0.957  | 0.927  |  0.942   |      96      |
    |     象鼻蟲     |   0.985   | 0.944  |  0.964   |      71      |
    |  象鼻蟲(蟲卵)  |   1.000   | 0.500  |  0.667   |      2       |
    |    白葉枯病    |   0.737   | 0.875  |  0.800   |      16      |
    |   胡麻葉枯病   |   0.364   | 0.800  |  0.500   |      5       |
    |    葉稻熱病    |   0.843   | 0.907  |  0.874   |     107      |
    |  捲葉蟲(食痕)  |   0.604   | 0.743  |  0.667   |      74      |
    |  捲葉蟲(縱苞)  |   0.000   | 0.000  |  0.000   |      8       |
    |     紋枯病     |   0.947   | 0.818  |  0.878   |      22      |
    |     稻心蠅     |   0.818   | 0.964  |  0.885   |      56      |
    |     白尖病     |    nan    | 0.000  |  0.000   |      1       | 
    
    兩個預訓練模型皆在**胡麻葉枯病**、**捲葉蟲(縱苞)**以及**白尖病**等類別有較差的分類表現
    (macro-F1 < 0.6)。

#### 影像增強處理

    
| 預訓練模型  | 影像增強處理 | Macro-Precision | Macro-Recall | Macro-F1 |
|:-----------:|:------------:|:---------------:|:------------:|:--------:|
| ConvNeXtV2  |    對照組    |      0.872      |    0.809     |  0.805   |
| ConvNeXtV2  |    多尺度    |      0.896      |    0.795     |  0.799   |
| MobileNetV4 |    對照組    |      0.771      |    0.729     |  0.706   |
| MobileNetV4 |    多尺度    |     0.083      |     0.443         |0.126          |

多尺度之影像增強處理對於辨識效能的提升影響較小並且在 MobileNetV4 之微調模型的辨識效能有明顯下降的趨勢。

#### t-SNE 之結果

![ConvNeXtV2 (block)](https://raw.githubusercontent.com/liao-habbit/Rice_Diseases_and_Pest_MLCmodel/main/example/ConvNeXt-tiny%20%28block%29%20tSNE%20results.png)

圖一、ConvNeXtV2 (block) 的 tSNE 結果圖，上排左 1 為所有類別在特徵空間中的散佈情形，其餘圖片則為各個類別的散佈情形。多標籤的辨識結果會以綠色正方形、黃色三角形以及紅色叉叉分別對應完全正確、部分正確與完全錯誤。t-SNE 僅能根據各群之間是否不重疊，判斷模型所產生出的特徵向量具有區分不同類別的能力。 ConvNeXtV2 (block) 確實能區分部分類別，然而會將胡麻葉枯病、捲葉蟲(食痕)、捲葉蟲(縱苞) 以及白尖病歸類在不同類別。 t-SNE 無法根據群與群之間的距離評估多標籤的照片是否靠近特定的類別，可以比對葉稻熱病與捲葉蟲(食痕)的綠色正方形的具體位置。

![ConvNeXtV2 (linear probing)](https://raw.githubusercontent.com/liao-habbit/Rice_Diseases_and_Pest_MLCmodel/main/example/ConvNeXt-tiny%20%28linear-probe%29%20tSNE%20results.png)

![MobileNetV4 (block)](https://raw.githubusercontent.com/liao-habbit/Rice_Diseases_and_Pest_MLCmodel/main/example/MobileNetV4%20%28block%29%20tSNE%20results.png)

![MobileNetV4 (linear probing)](https://raw.githubusercontent.com/liao-habbit/Rice_Diseases_and_Pest_MLCmodel/main/example/MobileNetV4%20%28linear-probe%29%20tSNE%20results.png)

