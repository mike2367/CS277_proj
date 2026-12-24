# Forecasting abnormal return intervals

For each issuer at the market open, estimate the probability of an abnormal return interval over the next ten trading sessions, including the session that opens that day. The [diagram](figures/method/pipeline.png) separates the inputs available at the opening from the closing prices used to measure outcomes.

## 1. Observations and time

Index trading sessions by $t$, issuers by $v$ and forecast offsets by $k=1,\ldots,H$, with $H=10$. The 87 issuers have distinct SEC identifiers. Map each filing to the first 09:30 New York opening strictly after acceptance. Drop filings outside the calendar. An anchor belongs to a split only if $t$ and $t+H-1$ both belong to it.

Use 2015 for initialization, 2016–2020 for fitting, 2021 for validation and 2022–2023 for testing. The [filing audit](../data/audits/edgar_checks.csv) lists 18 acceptance times and the corresponding openings.

## 2. Outcome path

Let $r_{vt}$ be the adjusted close-to-close return. Fit a Huber regression for each issuer on the previous 120 sessions, leaving a three-session gap before each refit. Refit every five sessions. The regressors $x_{vt}$ include an intercept, the mean return of the other issuers, weekday indicators, market volatility and standardized log volume.

Let $X_v$ be the last fitted design matrix and $\hat\sigma_v$ the root mean square of the fitted residuals after clipping their magnitudes at three scaled median absolute deviations. Set $\epsilon=10^{-8}$ and let $I$ be the identity matrix.

$$
a_{vt}=r_{vt}-x_{vt}^{\top}\hat\beta_v,\qquad
u_{vt}=\frac{a_{vt}}{\hat\sigma_v\sqrt{1+x_{vt}^{\top}(X_v^{\top}X_v+\epsilon I)^{-1}x_{vt}}}.
$$

Let $c_t$ be the cross-sectional root mean square of $u_{vt}$ and $\bar c_t$ its trailing 120-session mean.

$$
s_{vt}=u_{vt}\bar c_t/c_t,\qquad
Z_{vt}(k)=k^{-1/2}\sum_{j=0}^{k-1}s_{v,t+j}.
$$

The current close enters the outcome path. Only past closes enter the forecast.

## 3. Interval labels

For each issuer, retain complete training windows whose anchors are more than three sessions from a material filing by that issuer. Set the high threshold at the 95th percentile of the window maxima of $|Z|$. Set the lower threshold at the 85th percentile of the pooled absolute path values, capped at the high threshold.

Choose the smallest run length of at least two for which the mean number of high-threshold runs of that length or longer is at most 0.05 per reference window. Find the first run at or above the lower threshold that reaches the high threshold and meets the length requirement.

A qualifying run defines occurrence $\delta=1$, onset $T$, observed end $U$, length $D=U-T+1$ and peak $V=\max_{T\le k\le U}|Z_{vt}(k)|$. The sign $R$ follows the sum of abnormal returns $a$ during the run. If $U=H$, the length is right-censored. If no run qualifies, set $\delta=0$ and leave the conditional targets undefined.

## 4. Directed peer graph

Let $E_{ut}$ indicate a material filing by source $u$ at opening $t$. For each recipient $v\ne u$ and delay $\tau=0,\ldots,5$, let $n_{u\tau}$ count source events with both sessions in training. Estimate the nonnegative excess absolute shock, assigning zero when no pair is available.

$$
b_{vu}(\tau)=\frac{n_{u\tau}}{n_{u\tau}+15}
\left[\operatorname{mean}_{t:E_{ut}=1}|s_{v,t+\tau}|-\operatorname{mean}_t |s_{vt}|\right]_+.
$$

Here $[z]_+=\max(z,0)$. Retain the earliest maximizing delay, using one session when every score is zero.

Divide each pair's maximum by the largest maximum across pairs. Average the normalized score and a positive return correlation, setting correlations outside each recipient's top 20 to zero. Retain up to eight positive incoming links and normalize each recipient's weights to sum to one. The [edge table](../results/graph/edges.csv) records the source, recipient, weight, delay and rank of each link.

## 5. Inputs and prediction

The local vector contains 14 price variables and ten filing indicators or timing measures. Each graph aggregates ten peer features. Let $g_M$, $g_I$ and $g_P$ denote the market, industry and directed peer aggregates. For a link with delay $\tau$, the aligned filing uses $t-\tau$ and the aligned realized shock uses $t-\max(1,\tau)$.

$$
x=[x_{\mathrm{local}},g_M,g_I-g_M,g_P-g_I]\in\mathbb R^{54}.
$$

Boosted trees estimate occurrence and three conditional distributions. LagHurdleNet encodes the four blocks separately and combines them with softmax weights and a local residual connection.

The neural onset head assigns mass $p_0$ to no interval and $p_{kr}$ to each onset and sign $r\in\{-,+\}$. The other heads condition on the network state and expected onset given occurrence.

$$
P(\delta=1)=1-p_0,\qquad F(k)=\sum_{j=1}^k\sum_r p_{jr}.
$$

The onset loss is the negative log probability of the observed class. For a duration distribution $q$, use $-\log q_D$ for completed intervals and $-\log\sum_{d\ge D}q_d$ for censored intervals. Combine the duration loss $L_D$, intensity cross-entropy $L_V$ and continuous ranked probability score $L_C$ over positive rows with onset loss $L_T$ over all rows.

$$
L=L_T+0.15\left[L_D+(L_V+L_C)/2\right].
$$

Fit scalar temperatures by minimizing occurrence log loss on validation data. Average the calibrated tree and neural probabilities with equal weights. Combine the conditional distributions in proportion to each component's occurrence probability and rescale the combined occurrence logit on validation. Rank the issuers within each opening to select four alerts.
