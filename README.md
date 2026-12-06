# K-Means Image Segmentation for Shadow Removal in Aerial Photography

**Benjamin L. Dodson**

College of Computing and Informatics

University of North Carolina at Charlotte, Charlotte, NC 28223

Instructor: Dr. Minwoo Lee | 12/5/2026

## Abstract

Shadows in aerial photography can make objects under them difficult to see, inhibit land-cover classification, and taint consumer products that use aerial photography. One way of finding shadows is by using a neural network or logistic regression. These methods are supervised, meaning they require labeled photographs, which can be expensive to make, and the models can struggle in unfamiliar areas. The first goal of this study was to find out whether unsupervised k-means can compete with the supervised models and how it compares when moving to a new city. This study used the ShadowTransfer dataset, which is 2,250 aerial photos of Chicago, Miami, and Phoenix that have labeled shadow masks. $F_1$ scores measured how well the models performed. When testing on the cities the supervised models were trained on, k-means ($F_1$ 0.662) was worse than logistic regression ($F_1$ 0.688) and the neural network ($F_1$ 0.727); however, when moving to a city that had very different ground colors than what the supervised models were trained on, like Phoenix, k-means did perform better and was the most stable across cities. When moving from Chicago to Phoenix, k-means ($F_1$ 0.577) beat logistic regression ($F_1$ 0.082) and the neural network ($F_1$ 0.014), with a similar result from Miami to Phoenix. This is likely because the supervised models’ feature scale, weights, and cutoff are set once for the city they are trained in, whereas k-means adjusts its feature scale for each photo. The second goal was to find out if relighting could brighten the shadows and color-correct them without having shadow-free photos and how effective it was. This was tested on 89 test photos with added fake shadows. The RMSE value was calculated, which is done by taking the color difference between corresponding pixels, squaring it, taking the average, then taking the square root. The shaded and shadow reduction photos were compared to the same area in the photo without the shadow, which gave RMSE before and after. The scale is between 0 and 255; lower values are better. The RMSE value in the shadow was 52.7 to start with, dropping to 13.2 with the true mask, which beat mean/std color matching (14.9). K-means needs no labels and performs more consistently across the 3 U.S. cities tested, making it potentially useful in new cities. The shadow removal tool worked but depended heavily on the quality of detection and wasn’t perfect. Shadows are still visible, but they are much less noticeable.

## 1. Introduction

### 1.1 Problem Statement

Over the last 6 months I have been working for a company called 3D Adventure Printing on a project that overlays satellite imagery over DEM (digital elevation model) terrain data, making a 3D model that can be 3D printed and sold. A problem I ran into was that shadows would show up in the model sometimes and cause dark splotches. This got me wondering if I could use a machine learning algorithm to solve this problem. This project seeks to answer 2 research questions:

1. **Research Question 1 (RQ1):** Can unsupervised k-means clustering identify shadows as well as supervised logistic regression and a neural network trained with labeled shadow masks?

2. **Research Question 2 (RQ2):** Can the identified shadows be relit without shadow-free photographs, and is the output as accurate as using the mask?

### 1.2 Motivation and Challenges

It can be difficult to identify shadows. Just because an area is dark doesn’t mean it is a shadow. For example, a roof, asphalt, pond, and trees can be dark; however, they are not shadows. Furthermore, detection cannot reliably depend on color because places like Phoenix have a very different color scheme than Chicago. This can be clearly seen in Figure 3 later in the report. I ran into this exact problem when working on my terrain generation app where trying to use only one feature to find the shadows was inadequate.

### 1.3 Summary of Approach

The dataset used is ShadowTransfer, which has 2,250 aerial photos of Chicago, Miami, and Phoenix. Each pixel is described by 6 color features and 6 context features that tell the model about the pixels around it. Five different shadow detector algorithms were tested: brightness, Otsu, per-image k-means, logistic regression (LR), and a neural network (MLP). The settings are chosen using only the validation set, and the test set is not seen during this phase. Each of the models is scored once on the test set, and the main metric is $F_1$ with a confidence interval from a bootstrap. The tests for research question 1 are same-city test scores, alternate-city test scores, and a visual check on the UNC Charlotte campus aerial photography. For research question 2, this study uses the border-gain method, which does not require any no-shadow photos. Tests then add shadows to 89 test pictures and test against the no-shadow version how well the method removes the shadow. The test metric is RMSE, which compares color differences in an area. The border-gain method is compared against the mean/std color matching method using the true mask.

## 2. Background and Related Work

One way to find shadows is using just brightness as it is the number one indicator. Otsu’s method discusses a way of segmenting an image into 2 colors by maximizing variance (Otsu). This method works OK in some cases, but the problem is it tends to misclassify dark objects. However, this serves as one of the 2 baselines to compare against.

Another way to go about this is called K-means developed by Lloyd at Bell Labs originally for quantizing signals in pulse-code modulation (PCM). The algorithm simply attaches each data point to its nearest of K center points that were chosen at random. Then the center moves to minimize the distance to each point and this loops until the center stops moving. This can create issues if the centers are too close together. There is another algorithm called K-means++ developed by Arthur and Vassilvitskii that instead of randomly placing the center point makes the probability of farther distances from the last placed center more likely (Arthur and Vassilvitskii).

This study compares K-means to 2 supervised learning algorithms: logistic regression and MLP (Pedregosa et al.) from scikit-learn. In the future for possibly better results a good next step would be to use a U-Net deep network; they use the shape of whole objects instead of going one pixel at a time which could have better results (Ronneberger et al.). The ShadowTransfer paper shows that training in one city and moving to another often yields worse performance in the new city (Mittal et al., "ShadowTransfer").

Reinhard developed a method of making one image take on the color profile of another image mathematically. The way he did this was to convert the image from RGB to lαβ then he would match the mean and standard deviation of the two photos and convert back (Reinhard et al.). This serves as the comparison shadow removal algorithm, matching each shadow to its surroundings, not to another image.

The paper Bootstrap Methods discusses testing how results change with a slightly different set of data. In this test, 30 sessions were sampled with replacement from Chicago and Miami each with 5 photos and 15 sessions from Phoenix each with 10 photos also resampled. The test calculated the $F_1$ score 10000 times and took the middle 95%. It tests this by resampling existing data so there is no need to go out and find new data. Running this programmatically thousands of times shows how confident to be in the score (Efron). This project used it to find the confidence intervals.

The neural network is trained using the Adam method of adjusting the weights. The paper discusses how much neural network weights should be changed at one time (Kingma and Ba).

NAIP (National Agriculture Imagery Program) provided the ShadowTransfer images and the UNC Charlotte photos used for testing (Microsoft; United States Department of Agriculture).

This experiment differs because the ShadowTransfer paper shows that models struggle in new cities. It seeks to find out if using a different method that doesn’t require labels helps this issue. This work also attempts to remove shadows without having the satellite image when the shadow is not there.

## 3. Data and Exploratory Analysis

### 3.1 Dataset Description

The dataset used is called ShadowTransfer from Hugging Face, which is a set of 2,250 RGB PNG tiles (384 × 384 px at 0.3 m/pixel ground sample distance (GSD), ~115m x 115m each) each with a correct shadow mask (Mittal et al., ShadowTransfer) from Chicago, Miami, and Phoenix. These are photos of cities, so a lot of the shadows come from buildings and trees. The tiles are split into 450 for training, 150 for validation, and 150 for testing in each city. There are 147,456 pixels in each tile, so there are about 330 million labeled pixels. The supervised models are trained on 150 random pixels from each training tile totaling 202,500 pixels (1,350 training tiles × 150 = 202,500).

![Figure 1](figures/report/Figure_01_samples.png)

*Figure 1: Sample from the ShadowTransfer v1.0 dataset used for the experiment. The white in the masks is where the shadows truly are.*

### 3.2 Exploratory Data Analysis

Figure 1 shows images from the 3 cities and how the shadows tend to either be splotches from trees or rectangles from structures. In the masks, dark objects like asphalt and roofs are not marked on the mask. Color differences also appear between the cities with Miami being brighter, Phoenix being redder, and Chicago more muted. Figure 2 shows that shadows are actually quite rare; only around 9.65% of test pixels in the dataset are shadows. This means a model that always picks no shadow will have a high accuracy (90.4%); however, its $F_1$ score will be 0. The $F_1$ score is the harmonic mean of recall and precision, so it is a better representation for how a model is performing than accuracy. Figure 3 shows that there is overlap between the lit and shadow pixels in brightness, saturation, and blue ratio, and this is why any one feature is not enough to get good results. It also shows that there are major differences between the cities so training on these and then moving to a new city can cause the model to fail.

![Figure 2](figures/report/Figure_02_shadow_share.png)

*Figure 2: The graph shows the percent of pixels that are shadow pixels out of all the images for each city.*

![Figure 3](figures/report/Figure_03_color_histograms.png)

*Figure 3: The image shows a 3x3 grid of histograms. The yellow line represents lit pixels and the black line represents shadow pixels. The x axis is brightness, saturation, and blue ratio and the y axis is density.*

### 3.3 Feature Engineering and Preprocessing

$$V=\max(R,G,B),\quad S=\frac{V-\min(R,G,B)}{\max(V,10^{-6})},\quad \text{blue\_ratio}=\frac{B}{\max(R+G+B,\,10^{-6})}$$

$$\mu_7=\text{Uniform}_{7\times7}(V),\quad \text{relV}=\frac{V}{\max(\mu_7,\,10^{-3})},\quad \sigma_7=\sqrt{\max\left(\text{Uniform}_{7\times7}(V^2)-\mu_7^2,\;0\right)}$$

$$\text{edge}=\sqrt{\text{Sobel}_y(V)^2+\text{Sobel}_x(V)^2},\qquad \text{blur}_\sigma=G_\sigma * V\;\;(\sigma\in\{4,12\})$$

The models go through each pixel and determine whether that pixel is in a shadow or not. Features are how each pixel is described. There are 6 color features:

- R,G,B

- V(brightness)

- S(saturation)

- Blue Ratio = B/(R+G+B)

The blue ratio was problematic because when going from Chicago and Miami to Phoenix the ground color’s blue value changes significantly, so the models struggled going to Phoenix after being trained in the other 2 cities.

There are also 6 context features:

- Local mean: Brightness of the 7x7 area around the pixel.

- Relative V: The pixel brightness relative to the local mean brightness.

- Local std: The standard deviation of the 7x7 area of pixels around the pixel.

- Edge strength: How much change in brightness there is from one side to the other

- Blur at 4px and 12px: Mean brightness around a pixel at 2 different sizes.

The color features alone are not enough to identify a shadow because a car or lake can be the same color as a shadow. Because of this, 6 context features were added that tell the model what is around it. These features are computed on photos before flattening the pixels as they need the context of what's around it. The pixels are then flattened into one row per pixel with 12 columns.

## 4. Methods

### 4.1 Model Selection Rationale

The models were not selected randomly. During my Intro to ML class at UNC Charlotte, my professor was discussing K-means image segmentation. I knew that neural networks and logistic regression could struggle finding shadows when moving to a new city, so I was curious if K-means could possibly help with this. Each of the 5 models adds something that the previous did not have. Brightness is the base model; it simply checks whether a pixel is under or over a certain brightness. Otsu adds a cutoff that adapts to each photo. K-means uses 6 features at once to decide whether a pixel is in shadow. Logistic regression and the neural network then add 6 context features for each pixel about what is around that pixel. Each layer adds something new.

### 4.2 Baselines and Per-Image K-Means

$$t^*=\arg\max_t \frac{\left(\mu\,\omega_0(t)-\mu_0(t)\right)^2}{\max\left(\omega_0(t)\,(1-\omega_0(t)),\,10^{-12}\right)}$$

$$\omega_0(t)=\sum_{b\le t}p_b,\qquad \mu_0(t)=\sum_{b\le t}p_b\,c_b,\qquad \mu=\sum_{b}p_b\,c_b$$

$t^*$ is the brightness cutoff with the maximum score and it is computed for every photo. This score becomes larger when there is a big difference between the light and dark areas. A cutoff breaks the light and dark into 2 groups and then is adjusted to maximize the score.

The brightness model $V_i < t$ simply checks whether pixel $i$’s brightness $V_i$ is under the threshold $t=0.38$ and if so classifies it as a shadow. The threshold $t$ stays the same for every photo.

$$Z_{i,d}=\frac{F_{i,d}-\bar F_d}{\sigma_d+10^{-6}},\qquad \min_{\{\mu_c\}_{c=1}^{k}}\sum_{i=1}^{6000}\min_{c\in\{1,\dots,k\}}\lVert Z_i-\mu_c\rVert_2^2$$

$$r_j=\frac{\bar V_{(j)}}{\max(\bar V,\,10^{-6})},\qquad \text{shadow}(j)\iff r_j\le g$$

$Z_{i,d}$ is the standardization of feature $d$ for pixel $i$ and it centers all 6 color features around 0 with a spread of 1 for each photo. $\bar F_d$ is the mean of feature $d$ in that photo and $\sigma_d$ is the standard deviation of feature $d$ in that photo. This allows K-means to adapt to each photo independently.

The K-means objective formula places 8 cluster centers for k-means so the pixels are as close to the center point as possible. $\mu_c$ is the center of the cluster $c$ and $Z_i$ is the location of pixel $i$ in color space. The pixels are matched to their nearest center point. The center points are fit on 6,000 random pixels. Then every pixel is assigned a center point.

$r_j$ is the measure of how bright a cluster is compared to the whole photo. It divides cluster $j$’s average brightness $\bar V_{(j)}$ by the average brightness of the photo for all the clusters. If $r_j \le 0.675$ where $g=0.675$, it classifies that as a shadow.

### 4.3 Supervised Models and Spatial Cleanup

$$\mathcal{L}_{LR}(w,b)=\tfrac12\lVert w\rVert_2^2-C\sum_{i=1}^{N}w_{y_i}\Big[y_i\ln\hat p_i+(1-y_i)\ln(1-\hat p_i)\Big],\quad w_c=\frac{N}{2N_c}$$

$\mathcal{L}_{LR}$ is a measure of how bad the weights are; it is what the model seeks to minimize. The formula penalizes confidently wrong answers more than less confident wrong answers. The model class weight $w_c$ counts shadow pixels 10x because shadow pixels are rare. The formula also keeps weights small to avoid overfitting. The $w$ is the learned weight and $b$ is the bias. $p_i$ is the probability based on the model's current weights a pixel is a shadow, and $y_i$ is the true label for the pixel. $C$ balances the size of the weights and was set to 10 during validation.

$$h_i=\max(0,\,W_1x_i+b_1),\qquad p_i=\sigma(w_2^\top h_i+b_2),\qquad \hat y_i=\mathbf{1}[p_i\ge\tau]$$

The neural network uses 12 features $x_i$, including the color features and context features. Each of those 12 features is linked to 64 hidden values $h_i$. The model then takes the weighted sum of those values and applies the sigmoid function to it to get $p_i$, a probability between 0 and 1. The ReLU function sets the hidden value equal to 0 if it is negative. This allows the neural network to have a curved boundary which logistic regression does not have. $\hat y_i$ is classified as a shadow if $p_i$ is greater than or equal to $\tau$, which the validation run set to 0.325.

$$M_{\text{clean}}=\big((M_{\text{pad}}\circ B_{3\times3})\bullet B_{3\times3}\big)[3{:}{-3},\;3{:}{-3}]$$

This is the cleanup equation. It starts off with M, which is the shadow map the model made. First, the map is padded, extending each side out with whatever value is on its edge either shadow or lit 3 pixels. This is so the edges of the shadow are not removed along an edge. Each pixel is then checked for whether or not all 8 pixels around it are also shadow and if they are not, it is removed. This removes any shadow block that can't fit a 3x3 box anywhere inside it. Every remaining pixel then grows outward on all 8 of its sides and then grows one more time. The first grow restores the outer edge of each shadow, then the second grow removes any tiny holes in the shadows. It then shrinks one more time so the shadow is back to its original size and crops the whole map 3 pixels from each side to remove the padding.

### 4.4 Physics-Based Border-Gain Shadow Removal

$$\text{gain}_c=\exp\big(\alpha(\mathrm{LG}+\mathrm{LC}_c)\big),\qquad s=\min\left(1,\;\frac{\text{cap}_{\text{reg}}}{\max_c(x_c\,\text{gain}_c)}\right)$$

$$\text{out}_c=x_c\max(\text{gain}_c\,s,\;1)-1,\qquad x_c=I_c+1$$

These equations make up the shadow removal algorithm. LG is the brightness ratio between the shade and sunlit area. $\mathrm{LC}_c$ is the brightness ratio for red, green, and blue between shaded and not shaded divided by the overall brightness gain. $\alpha$ says how much the pixel is shadow from 0-1. The exp() is simply there because the values have a ln() on them to easily calculate the geometric mean.

$s$ is the safety factor; if the gains are too bright it shrinks them. The $\text{cap}_{\text{reg}}$ is the maximum brightness any pixel is allowed to get when removing the shadow. $\max_c$ is the max value of $x_c\,\text{gain}_c$ which is what each pixel would become after multiplying out. The fraction goes over 1 when the brightest a pixel could be is less than $\text{cap}_{\text{reg}}$ and when that happens the min() function makes it 1 if the fraction is over 1 so nothing happens to the gain because it's multiplied by 1. When the fraction is under 1 it shrinks the gain.

The last equation is $\text{out}_c$ and it is the final color channel value. It multiplies the safety factors by the gain for that color. If the final factor is less than 1 it is set to 1 because having it below 1 would make it darker which would not make sense. The pixel color value is then multiplied by the final adjustment.

## 5. Results and Analysis

### 5.1 Experimental Setup & Evaluation Metrics

Using the split described in Section 3.1, the experiment used the validation photos to pick the settings for the models. No model was able to see the test data while setting the model settings. There is a freeze step between the validation and test step where all the model settings are saved to a file and then pulled back in for testing. The C value for logistic regression and hidden layer size for the neural net are set using 1000 random pixels per photo. This is because they have to be retrained for each tested value, so it keeps it small enough to not take too long. The settings that are cheap to check, like probability cutoff, k, the k-means rule, and the darkness guard use all of the pixels in the validation set.

To score each pixel, each model prediction is compared to the answer key shadow mask. Each pixel falls into one of four categories: true positive, false positive, false negative, and true negative. From there, the metrics are calculated:

$$\text{Precision}=\frac{TP}{TP+FP},\qquad \text{Recall}=\frac{TP}{TP+FN}$$

$$F_1=\frac{2TP}{2TP+FP+FN},\qquad \text{IoU}=\frac{TP}{TP+FP+FN}$$

- **Precision**: measures the percentage of predicted shadow pixels that are actually shadows.

- **Recall**: measures the percentage of the true shadow pixels, how many were found.

- **IoU**: measures the overlap between predicted pixels and the actual shadow.

- **Accuracy**: measures the percentage of predictions that were correct.

When calculating $F_1$, the counts are pooled so that each pixel has the same effect on the outcome. A macro average is also reported that is the average of F1s for each city because Phoenix has so few shadow pixels it can be unfairly weighted. Uncertainty was also calculated with a 95% confidence interval of 10,000 bootstraps sampling within each city. All the different methods take less than 0.1s per photo on a CPU.

### 5.2 Held-Out Test Performance, Tuning & Ablations

*Table 1: Comparison of the 7 detectors with the 450 test photos, same city. Settings were chosen on the validation set. Brackets show the 95% bootstrap confidence interval. The t = decision threshold for logistic regression and neural network. The g = the guard for k-means and Otsu.*

| **Detector** | **Setting (Val-Selected)** | **Test F1 [95% CI]** | **IoU** | **Prec.** | **Rec.** | **Acc.** | **Chi / Mia / Phx F1** |
|---|---|---|---|---|---|---|---|
| Always lit (baseline) | — | 0.000 | 0.000 | — | 0.000 | 0.904 | 0.00 / 0.00 / 0.00 |
| Otsu (per image) | V, guard=0.75, clean | 0.456 [0.434–0.478] | 0.296 | 0.340 | 0.695 | 0.840 | 0.45 / 0.58 / 0.30 |
| Brightness threshold | V < 0.38, clean | 0.507 [0.471–0.545] | 0.340 | 0.413 | 0.656 | 0.877 | 0.61 / 0.39 / 0.56 |
| K-means (fixed defaults) | Color, k=4, darkest, g=0.7 | 0.639 [0.623–0.656] | 0.470 | 0.609 | 0.672 | 0.927 | 0.70 / 0.68 / 0.47 |
| K-means (tuned) | Color (6), k=8, all, g=0.675 | 0.662 [0.643–0.681] | 0.495 | 0.628 | 0.701 | 0.931 | 0.71 / 0.66 / 0.58 |
| Logistic regression | Color+Ctx (12), C=10, τ=0.775 | 0.688 [0.672–0.703] | 0.524 | 0.621 | 0.771 | 0.932 | 0.69 / 0.74 / 0.59 |
| **Neural network (MLP)** | **Color+Ctx (12), (64,), τ=0.325** | **0.727 [0.710–0.743]** | **0.572** | **0.688** | **0.772** | **0.944** | **0.74 / 0.75 / 0.66** |

![Figure 4](figures/report/Figure_04_tuning.png)

*Figure 4: Shows setting validation tests for brightness, Otsu and K-means.*

Table 1 shows that the best $F_1$ test score was the neural network then logistic regression, k-means, brightness, and Otsu. The reason the 3 machine learning models were better than the 2 baselines was because of precision; the baselines predicted shadows on dark objects too often. K-means trailed logistic regression and the neural network partly because its recall was a lot lower, so it was missing a lot of shadows the other 2 were getting. The K-means rule mattered more than the K number of clusters and it chose the rule ‘all’ which decides during validation where the brightness cutoff is for the clusters. Even though K-means trailed the 2 other ML models it was a big jump up from the brightness and Otsu. K-means also scored very well on its default setting; tuning it was only a small benefit (Figure 4).

![Figure 5](figures/report/Figure_05_f1_by_city.png)

*Figure 5: Shows the F1 scores with their confidence intervals for the 3 cities, all test pixels, and the mean of the 3 cities.*

Looking at Figure 5, the differences between the algorithms are all statistically significant. However, two are only barely significant: logistic regression - k-means and brightness - Otsu. K-means actually beats logistic regression in Chicago, though not significantly. The neural network beat K-means significantly in every city and beat logistic regression in Chicago and Phoenix. The main jump came from moving from the baseline algorithms to the machine learning algorithms and also going from k-means to a neural network.

![Figure 6](figures/report/Figure_06_ablation.png)

*Figure 6: The figure shows the 3 machine learning models and how they changed when adding cleanup and context.*

Six of the 12 features are context features that give the models information about what is around that pixel. In Figure 6, the supervised models gained about 0.04-0.05 from the context which is small. However, K-means loses 0.016 by context. For K-means the validation ended up dropping the 6 extra features using color only. After the models have run, a cleanup algorithm runs that removes very small shadows and thin lines and fills small holes in a shadow. All of the models benefited from this but k-means and the 2 baseline models benefited the most (+0.02 to +0.03 $F_1$ vs. about +0.01) because they work only with color without context.

![Figure 6b](for_report/phoenix_cleanup_fails_solar.png)

*Figure 6b: Shows a solar farm with its true mask and predicted mask before and after cleanup.*

Figure 6b shows an example of when the cleanup algorithm actually hurts performance. In this example it's a solar farm with thin dark shadows along each row of panels. K-means mostly gets these shadows however afterwards the cleanup algorithm went in and removed them. Although the cleanup algorithm helped overall, there are still some instances where it hurt.

![Figure 7](figures/report/Figure_07_precision_recall.png)

*Figure 7: Graph with recall on x axis and precision on y axis and the settings each model chose to maximize both.*

Figure 7 shows that the neural network curve is above the logistic regression curve over the whole curve, which supports the neural network being chosen over logistic regression. The recall is fairly close together for all the models but the precision is much lower on the baseline models because of their tendency to have false positives on dark objects.

![Figure 8](figures/report/Figure_08_example_overlays.png)

*Figure 8: Shows the 5 different models being used in 1 photo from each of the cities.*

Figure 8 shows how the algorithms compare on real photos. The neural network and logistic regression tend to be very good at finding tree shadows, likely due to the fact that tree shadows are pretty similar across all the cities. In the Chicago photo, the neural network far outperforms any of the other algorithms. It even starts to catch those partially bright tree shadows on the highway which all the other algorithms are missing. In the Phoenix photo, the brightness algorithm does very well. This is because shadows are much darker than the bright sand in sunlight.

![Figure 9](figures/report/Figure_09_failure_cases.png)

*Figure 9: Shows the 4 worst F1 scored photos for the neural network and K-means.*

These are the 4 worst $F_1$ scored images for K-means and MLP. For the neural net it appeared to be struggling in the desert. However, examining the original photos shows that the neural network's worst one is actually a badly labeled image and K-means’ worst one is also badly labeled. This is shown in Figure 15 (Section 6.2). The neural network did have an actual false positive on a lake and on some cars. It can mistake water for a shadow because water has similar features to a shadow like brightness and even the blue coloring.

When there are no shadows at all in a photo, k-means and Otsu performed better when looking solely at whether the model flagged any pixels (8 and 2 of 69 photos flagged). Logistic regression and the neural network did flag more shadow-free photos, but they only flagged a small amount on those photos. Brightness had the most false alarms here with 44 compared to the next being 22.

### 5.3 Cross-City Transfer & UNC Charlotte Out-of-Domain Test

*Table 2: Shows how training in one city and moving to another changes F1 scores.*

| **Model** | **Train Chicago → (Chi / Mia / Phx)** | **Train Miami → (Chi / Mia / Phx)** | **Train Phoenix → (Chi / Mia / Phx)** |
|---|---|---|---|
| **K-means** | 0.707 / 0.662 / **0.577** | 0.663 / 0.687 / **0.504** | 0.699 / 0.650 / 0.584 |
| Logistic regression | 0.722 / 0.680 / 0.082 | 0.656 / 0.723 / 0.228 | 0.644 / 0.573 / 0.647 |
| Neural network (MLP) | 0.759 / 0.544 / 0.014 | 0.716 / 0.760 / 0.172 | 0.658 / 0.600 / 0.674 |

![Figure 10](figures/report/Figure_10_cross_city.png)

*Figure 10: Shows how the models perform when moving to a new city.*

Table 2 and Figure 10 show how well models trained and validated in one city perform when moving to another. The 2 supervised models performed very poorly when training in Miami or Chicago and moving to Phoenix ($F_1$ 0.01 to 0.23 vs. 0.50 to 0.58 for K-means). The reason they perform so badly going to Phoenix is likely that one of the features is the blue ratio. In Chicago and Miami the model learns that the sunlight is yellowish-red, so when the blue value increases there is more likely to be a shadow there. However, when moving to Phoenix with its red sandy ground this cancels out the blue increase from the sun not being there. Another interesting find is although K-means isn’t as good overall, it shines when moving to an unfamiliar city like Phoenix.

![Figure 11](figures/report/Figure_11_uncc_outside.png)

*Figure 11: Shows the 3 machine learning models being used on areas of the UNC Charlotte campus.*

*Figure 11* is the UNC Charlotte campus. There are no answer keys for this, but observations can still be made on it. In the first example (dorm buildings) and the bottom one (woods), logistic regression and the neural network look to do a really good job. However, as seen earlier with the lake in Miami, logistic regression and the neural network have problems with the water. Issues with blue also appear again as the blue turf field is classified as a shadow by logistic regression and the neural network.

### 5.4 Shadow Removal & Synthetic RMSE Benchmark

*Table 3: Shows how border gain shadow removal compares with Mean + std.*

| **Method (89 Synthetic Test Photos)** | **RMSE Inside Shadow [95% CI]** | **3-px Ring (Soft Edge)** | **3-px Ring (Hard Edge)** |
|---|---|---|---|
| No correction | 52.71 [49.97–55.47] | 14.96 | 0.00 |
| Mean + std matching, true mask | 14.95 [13.82–16.07] | 16.88 | 20.61 |
| Border gain without matte, true mask | 13.22 [12.32–14.13] | 14.96 | 0.00 |
| **Border gain (final matte), true mask** | **13.19 [12.32–14.07]** | **9.33** | **10.97** |
| Border gain (final matte), MLP mask | 31.89 [28.98–35.02] | 14.52 | — |

To test research question 2, without shadow-free versions of the same photos, fake shadows were added to 89 test photos in order to test the process. The shadow removal algorithm is told exactly where the shadow is, so there are no detection mistakes. The border-gain algorithm compares the pixels just outside the shadow to the pixels inside the shadow to determine how much they need to be adjusted. Using this method lowered RMSE from 52.71 to 13.19, where 0 is a perfect match so there was significant improvement. This is shown in Table 3 and Figure 12.

![Figure 12](figures/report/Figure_12_removal_examples.png)

*Figure 12: Shows the shadow removal algorithm working.*

The shadow removal lightens up the pixels that were identified. The algorithm works pretty well, but some of the shadows are still visible. Also, if the shadow identifier has a false positive, it can brighten something that wasn’t supposed to be brightened like a car or a roof. The brightening algorithm limits damage because of the pixel brightness comparison, but it still looks wrong.

![Figure 13](figures/report/Figure_13_synthetic_removal.png)

*Figure 13: Shows the border gain method compared to the mean + std up close and side by side.*

An initial attempt separated the shadows and for each shadow sampled the area around the shadow to know how much to brighten it. The problem with this method is the whole shadow gets brightened the same regardless of whether it's even dark or not. This was fixed by brightening each pixel according to how shadowed it looks, so pixels that are mismarked as shadow but are actually sun don't get the same brightening as actual shadows. This results in the halo no longer happening as shown in Figure 13.

Results confirm that shadows can be relit without shadow-free photos using the border gain method (RMSE 52.71 to 13.19 with the true mask). However, it is not as accurate with the neural network's mask (31.89), so detection is the bottleneck for now.

## 6. Conclusions

### 6.1 Summary of Findings

The goal of this project was to compare k-means image segmentation to a neural network and logistic regression in identifying shadows. K-means within cities that the neural network and logistic regression were trained on does not work better ($F_1$ 0.662 vs. 0.688 and 0.727). However, when moving to new unknown cities, K-means beats both of these models on average (average $F_1$ 0.63 vs. 0.48 and 0.45). For removing shadows from anywhere on the globe, k-means is the safer choice. Training on every part of the globe is impractical, so sacrificing a little bit of $F_1$ score to be more adaptable is fine. The reason K-means works better on unknown areas is because the neural net and logistic regression learn cues about the specific cities whereas K-means segments and scales each photo on its own. For RQ2: Yes, with the true mask the border gain method was able to bring the in-shadow error from 52.71 to 13.19. However, the neural network is not able to 100 percent accurately identify pixels so that is the bottleneck right now (RMSE 31.89 vs. 13.19 with the true mask).

### 6.2 Limitations, Future Work & What I Learned

A limitation of this experiment is that currently the models only look at individual pixels, which limits their learning. Even with the context features, they still are unable to see shape or size. The UNC Charlotte test and one of the Miami tests had large false positives on water that may not have happened if they could see shape and size.

![Figure 14](for_report/chicago_missing_shadow_label.png)

*Figure 14: Missed shadow in mask of a park in Chicago. The mask is missing a shadow under the highway.*

Another limitation was multiple masks mislabeled. Three were found, suggesting there are quite a few more. In Figure 14, the shadow under the highway was missed. This can lower precision and $F_1$ score.

![Figure 15](for_report/phoenix_desert_label_noise.png)

*Figure 15: Label noise in desert photos. The dataset's shadow labels (blue outlines) cover dark rocky patches and rough blobs beside only some bushes, while many similar bush shadows are unlabeled. Correct detections of those shadows count as false alarms, and labeled dark rock counts as missed shadow.*

Figure 15 stood out because it was the image the neural network scored the lowest on. After looking it over, inspection showed it was badly mislabeled. Large areas are highlighted that have very small shadows in them or none at all.

Future work could test a U-Net to see how that compares to this method. The U-Net can look at the whole image all at once, so it can identify shapes to help better find shadows. Another direction is training the supervised models on many more cities and then testing how they work when moving to a new city. Transfer to Phoenix may also improve with color augmentation that randomly varies the color of each photo to force the model to not only focus on color.

During this project I got a more in-depth understanding of how logistic regression class weighting works. I learned about why neural networks and logistic regression sometimes struggle when moving to unfamiliar data. I also saw how k-means could be useful for certain applications, especially my 3D terrain building app for removing shadows in a wider variety of places than is possible with the supervised models. The results also showed how differences in scaling features could make a drastic difference. K-means scaled its features for each photo and that's likely why it was able to move to a new city gracefully (Chicago to Phoenix $F_1$ 0.577 vs. 0.014) but the neural network, although it's much more complex than K-means, performed poorly because it scaled its features once for the whole training set.

## 7. Acknowledgement

### Data and software

This project used the ShadowTransfer dataset (Mittal et al.), released under CC-BY-4.0, which includes aerial imagery of Chicago, Miami, and Phoenix and corresponding shadow maps. The images of UNC Charlotte were obtained through USDA NAIP via Microsoft Planetary Computer. The code is written in Python using the libraries SciPy, NumPy, pandas, Matplotlib, scikit-learn, and Pillow.

### AI tools

I used Claude (Anthropic) with some use of Google Antigravity (Google) and ChatGPT (OpenAI) for helping me write the code and also for generating figures. The report was fully written by me. I had the idea for the project from another project I have been working on around terrain generation. Design decisions were at times assisted by AI, but I made final decisions and interpreted and checked the results.

### Thanks

Thank you to Dr. Lee and the TA for a great semester.

## 8. Source Code

Code: https://github.com/bdodson7-coder/satellite-shadow-removal (Python, CPU only; `SEED = 0` in `src/data.py` makes the results reproducible).

```
pip install -r requirements.txt
python src/download_data.py   # ShadowTransfer, about 617 MB, downloaded once
python src/run_all.py         # about 45 minutes on a laptop CPU; rebuilds results/ and figures/ (including figures/report/)
```

## 9. References

Arthur, David, and Sergei Vassilvitskii. "k-means++: The Advantages of Careful Seeding." *Proceedings of the Eighteenth Annual ACM-SIAM Symposium on Discrete Algorithms*, 2007, pp. 1027–35.

Efron, Bradley. "Bootstrap Methods: Another Look at the Jackknife." *The Annals of Statistics*, vol. 7, no. 1, 1979, pp. 1–26.

Kingma, Diederik P., and Jimmy Ba. "Adam: A Method for Stochastic Optimization." *International Conference on Learning Representations*, 2015.

Lloyd, Stuart. "Least Squares Quantization in PCM." *IEEE Transactions on Information Theory*, vol. 28, no. 2, 1982, pp. 129–37.

Microsoft. "National Agriculture Imagery Program (NAIP)." *Microsoft Planetary Computer*, planetarycomputer.microsoft.com/dataset/naip. Accessed 3 Dec. 2026.

Mittal, Shagun, et al. *ShadowTransfer*. Version 1.0 (revision 5bef90e), Hugging Face, 2026, doi:10.57967/hf/11483. Accessed 2 Dec. 2026.

---. "ShadowTransfer: A Geographic Transfer Benchmark for Overhead Shadow Detection." *Advances in Neural Information Processing Systems, Track on Evaluations and Datasets*, 2026. arXiv:2611.24904.

Otsu, Nobuyuki. "A Threshold Selection Method from Gray-Level Histograms." *IEEE Transactions on Systems, Man, and Cybernetics*, vol. 9, no. 1, 1979, pp. 62–66.

Pedregosa, Fabian, et al. "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning Research*, vol. 12, 2011, pp. 2825–30.

Reinhard, Erik, et al. "Color Transfer between Images." *IEEE Computer Graphics and Applications*, vol. 21, no. 5, 2001, pp. 34–41.

Ronneberger, Olaf, et al. "U-Net: Convolutional Networks for Biomedical Image Segmentation." *Medical Image Computing and Computer-Assisted Intervention – MICCAI 2015*, Springer, 2015, pp. 234–41.

United States Department of Agriculture, Farm Service Agency. *National Agriculture Imagery Program (NAIP)*. USDA NAIP Hub, naip-usdaonline.hub.arcgis.com. Accessed 3 Dec. 2026.
