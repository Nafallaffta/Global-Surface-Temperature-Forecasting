# SARIMA surface temperature cara YT

library(seastests)
library(forecast)
library(tseries)
library(fpp2)
library(tidyverse)
library(lmtest)
library(urca)
library(sarima)
library(ggplot2)

# Import Data
data <- read.csv(file.choose(), header = TRUE, sep = ",")
head(data)
attach(data)
data$Date <- as.Date(data$Date, format="%Y-%m-%d")
datats <- ts(data$Temperature, start=c(1941,12), end = c(2025,1), frequency=12)
is.ts(datats)
datats
data <- datats

# Plot Data Biasa
plot(data, main="Data Aktual Surface Temperature", xlab="Tahun", ylab="Surface Temperature")

# Test how many seasonality differences required
data %>%  nsdiffs()

# Plot Data secara musiman
ggseasonplot(data) #hasilnya menunjukkan setiap 12 bulan sekali, pola nya sama
# Periode Musiman = 12

# Plot data per subseries misal per bulan
ggsubseriesplot(data)

# Plot ACF PACF
Acf(data, lag.max = 48)
Pacf(data, lag.max = 48)

# Uji Stationer
adf.test(data) #Hasil data tidak stationer

# diferensi original
dif_original = diff(data)
plot(dif_original, main="Data Differencing Original (d=1)", xlab="Tahun")
adf.test(dif_original) #meskipun udh stationer, disini masih membentuk pola musiman, maka dicurigai varians nya belum konstan, jadi tetap harus diff lagi

# Test how many seasonality differences required
dif_original %>%  nsdiffs()

# diferensi musiman
dif_oriseason = diff(dif_original, lag = 12) #lag = periode musiman
plot(dif_oriseason, main="Data Differencing Original dan Musiman (d=1, D=1)", xlab="Tahun")
adf.test(dif_oriseason)

# Test how many seasonality differences required
dif_oriseason %>%  nsdiffs()

# di analisis ini kita asumsikan varians sudah konstan, dan hanya urus rataan saja tapi pada kenyataannya harus di uji juga apakah varians sudah konstan atau belum
# Identifikasi Orde
acf(dif_oriseason, lag.max = 48, main="Plot ACF")
pacf(dif_oriseason, lag.max = 48, main="Plot PACF")

# ARIMA(p,d,q)x(P,D,Q)s # d = 1 karena diff data asli (dif_original) # D = 1 karena diff musiman (dif_oriseason)
# ARIMA(p,1,q)x(P,1,Q)12 #  s = 12 karena periode musiman nya 12
# Kemungkinan Model: (1,0,1)x(0,1,2)12 ; (3,0,1)x(0,1,2)12
# (1,1,1)x(0,1,2)12 ; (3,1,1)x(0,1,2)12 ; (1,0,3)x(0,1,2)12
# (3,0,3)x(0,1,2)12 ; (1,1,3)x(0,1,2)12 ; (3,1,3)x(0,1,2)12

# Estimasi Parameter
M1 = Arima(data, order = c(1,0,1), seasonal = list(order=c(0,1,2), period=12))
M2 = Arima(data, order = c(3,0,1), seasonal = list(order=c(0,1,2), period=12))
M3 = Arima(data, order = c(1,1,1), seasonal = list(order=c(0,1,2), period=12))
M4 = Arima(data, order = c(3,1,1), seasonal = list(order=c(0,1,2), period=12))
M5 = Arima(data, order = c(1,0,3), seasonal = list(order=c(0,1,2), period=12))
M6 = Arima(data, order = c(3,0,3), seasonal = list(order=c(0,1,2), period=12))
M7 = Arima(data, order = c(1,1,3), seasonal = list(order=c(0,1,2), period=12))
M8 = Arima(data, order = c(3,1,3), seasonal = list(order=c(0,1,2), period=12))
models <- list(M1, M2, M3, M4, M5, M6, M7, M8)
model_names <- paste0("M", 1:8)
aic_df <- data.frame(Model = model_names, AIC = sapply(models, AIC))
print(aic_df)
best_idx <- which.min(aic_df$AIC)
cat("Model terbaik:", aic_df$Model[best_idx], "dengan AIC =", aic_df$AIC[best_idx], "\n")

summary(M2)

best_model <- M2 # Model with the lowest AIC
coeftest(best_model)

# fungsi MAPE
mape <- function(actual, predicted) {
  mean(abs((actual - predicted) / actual), na.rm = TRUE) * 100
}

# list model sudah ada: models (M1..M8) dan data time series 'data'
model_names <- paste0("M", 1:8)

mape_vals <- sapply(models, function(m) {
  fitted_vals <- as.numeric(fitted(m))
  actual_vals <- as.numeric(m$x)         # x adalah seri asli yang digunakan Arima
  mape(actual_vals, fitted_vals)
})

mape_df <- data.frame(Model = model_names, MAPE = mape_vals)
print(mape_df)

best_idx <- which.min(mape_df$MAPE)
cat("Model terbaik (MAPE):", mape_df$Model[best_idx], "dengan MAPE =", round(mape_df$MAPE[best_idx], 3), "%\n")

#### a. Normality
r <- residuals(best_model)
n	<- length(r) 
mean	<- mean(r)
sd	<- sd(r)
res	<- rnorm(n,mean,sd)
ks.test(r,res)


#### b. Autocorrelation
Box.test(r,lag=1,type=c("Ljung-Box"))

#### c. Homoscedasticity
h	<- r^2
Box.test(h,lag=1,type=c("Ljung-Box"))

# Evaluate model performance
accuracy(forecast(best_model))

# Uji Residual
checkresiduals(M2, plot = T)

#p value>0.05=terimah0=residual saling bebas=asumsi terpenuhi

# Visualisasi
plot(data)
lines(fitted(M2), col = "red")

# Forecasting
fc = forecast(M2, h=12)
fc
plot(fc)

# Model Autoarima
Mauto = auto.arima(data)
summary(Mauto)

# MAPE dan MSE Testing
test_lengths <- c(3, 4, 6, 12, 15)
mape_list <- c()
mse_list <- c()
for (n_test in test_lengths) {
  train_data <- head(data, -n_test)
  test_data <- tail(data, n_test)
  model <- Arima(train_data, order = c(3,0,1), seasonal = list(order=c(0,1,2), period=12))
  forecast_values <- forecast(model, h=n_test)$mean
  mape <- mean(abs((test_data - forecast_values) / test_data)) * 100
  mse <- mean((test_data - forecast_values)^2)
  mape_list <- c(mape_list, mape)
  mse_list <- c(mse_list, mse)
}
results <- data.frame(Test_Length = test_lengths, MAPE = round(mape_list, 4), MSE = round(mse_list, 4))
print(results)

# VISUALISASI
# Fit model SARIMA menggunakan data kecuali 3 data terakhir
n <- length(data)
train_data <- head(data, -3)
test_data <- tail(data, 3)

model <- Arima(train_data, order = c(3,0,1), seasonal = list(order=c(0,1,2), period=12))

# Ambil fitted values hanya untuk data training (sampai n-3)
fitted_values <- fitted(model)

# Forecast untuk 3 data terakhir (testing)
forecast_values <- forecast(model, h=3)$mean

# Buat data frame untuk visualisasi
df <- data.frame(
  Time = 1:(n),
  Original = data,
  Fitted = c(fitted_values, rep(NA, 3)),
  Forecast = c(rep(NA, n-3), forecast_values),
  IsLast3 = c(rep(FALSE, n-3), rep(TRUE, 3))
)

# Visualisasi dengan ggplot2 tanpa legend ganda
ggplot() +
  # Garis data asli sampai n-3 (biru)
  geom_line(data = df[1:(n-3), ], aes(x = Time, y = Original, color = "Data Asli", linetype = "Data Asli"), size=1) +
  # Garis 3 data aktual terakhir (ungu)
  geom_line(data = df[df$IsLast3, ], aes(x = Time, y = Original, color = "3 Data Terakhir", linetype = "3 Data Terakhir"), size=1) +
  # Garis fitted values (merah) sampai n-3
  geom_line(data = df[1:(n-3), ], aes(x = Time, y = Fitted, color = "Fitted Values", linetype = "Fitted Values"), size=1) +
  # Garis forecast untuk 3 data terakhir (hijau)
  geom_line(data = df[df$IsLast3, ], aes(x = Time, y = Forecast, color = "Forecast", linetype = "Forecast"), size=1) +
  scale_color_manual(values = c("Data Asli" = "blue", "3 Data Terakhir" = "purple", "Fitted Values" = "red", "Forecast" = "green")) +
  scale_linetype_manual(values = c("Data Asli" = "solid", "3 Data Terakhir" = "solid", "Fitted Values" = "solid", "Forecast" = "solid"),
                        guide = "none") +  # Hilangkan legend linetype
  theme_minimal() +
  labs(title = "SARIMA Forecast vs Actual (H=3) + Fitted Value",
       x = "Time",
       y = "Value") +
  theme(legend.title = element_blank(),
        legend.position = "bottom")

# Visualisasi dengan ggplot2 tanpa legend ganda & zoom 15 data terakhir
ggplot() +
  geom_line(data = df[1:(n-3), ], aes(x = Time, y = Original, color = "Data Asli", linetype = "Data Asli"), size=1) +
  geom_line(data = df[df$IsLast3, ], aes(x = Time, y = Original, color = "3 Data Terakhir", linetype = "3 Data Terakhir"), size=1) +
  geom_line(data = df[1:(n-3), ], aes(x = Time, y = Fitted, color = "Fitted Values", linetype = "Fitted Values"), size=1) +
  geom_line(data = df[df$IsLast3, ], aes(x = Time, y = Forecast, color = "Forecast", linetype = "Forecast"), size=1) +
  scale_color_manual(values = c("Data Asli" = "blue", "3 Data Terakhir" = "purple", "Fitted Values" = "red", "Forecast" = "green")) +
  scale_linetype_manual(values = c("Data Asli" = "solid", "3 Data Terakhir" = "solid", "Fitted Values" = "solid", "Forecast" = "solid"),
                        guide = "none") +
  coord_cartesian(xlim = c(n-14, n)) +  # Zoom ke 15 data terakhir
  theme_minimal() +
  labs(title = "SARIMA Forecast vs Actual (H=3) + Fitted Value (15 Data Terakhir)",
       x = "Time",
       y = "Value") +
  theme(legend.title = element_blank(),
        legend.position = "bottom")

library("openxlsx")
ts_data = read.csv(choose.files())
tail(ts_data)
library(forecast)
str(ts_data)

# 1. Ubah data ke time series
temp_ts <- ts(ts_data$Temperature, start=c(1941,12), frequency=12)

# 2. Fit SARIMA
M2 = Arima(temp_ts, order = c(3,0,1), seasonal = list(order=c(0,1,2), period=12))
summary(M2)
fitted_sarima <- fitted(M2)

# 3. Hitung MAPE SARIMA (in-sample)
mape_sarima <- mean(abs((temp_ts - fitted_sarima) / temp_ts)) * 100

# 4. Fit Holt-Winters
fit_hw <- HoltWinters(temp_ts, seasonal="additive")
fitted_hw <- fitted(fit_hw)[, "xhat"]

# 5. Hitung MAPE Holt-Winters (in-sample)
mape_hw <- mean(abs((temp_ts - fitted_hw) / temp_ts), na.rm = TRUE) * 100

# 6. Bandingkan
data.frame(
  Model = c("SARIMA", "Holt-Winters"),
  MAPE  = c(mape_sarima, mape_hw)
)
# --- Plot Data Aktual vs SARIMA vs Holt-Winters ---

# Buat plot kosong dengan data aktual
plot(temp_ts, 
     main = "Perbandingan Fitted Model SARIMA dan Holt-Winters",
     ylab = "Suhu Permukaan Global (°C)",
     xlab = "Tahun",
     col = "black",
     lwd = 2)

# Tambahkan garis fitted SARIMA
lines(fitted_sarima, col = "blue", lwd = 2, lty = 2)

# Tambahkan garis fitted Holt-Winters
lines(fitted_hw, col = "red", lwd = 2, lty = 3)

# Tambahkan legenda
legend("topleft", 
       legend = c("Data Aktual", "SARIMA Fitted", "Holt-Winters Fitted"),
       col = c("black", "blue", "red"), 
       lty = c(1, 2, 3),
       lwd = 2,
       bty = "n")

library(ggplot2)
library(dplyr)
library(tidyr)

# Buat tanggal sesuai panjang data
dates <- seq(as.Date("1941-12-01"), by = "month", length.out = length(temp_ts))

# Samakan panjang fitted SARIMA dan HW dengan data asli
fitted_sarima_full <- c(rep(NA, length(temp_ts) - length(fitted_sarima)), fitted_sarima)
fitted_hw_full     <- c(rep(NA, length(temp_ts) - length(fitted_hw)), fitted_hw)

# Gabungkan ke dalam satu data frame
df_plot <- data.frame(
  Date = dates,
  Actual = as.numeric(temp_ts),
  SARIMA = as.numeric(fitted_sarima_full),
  HoltWinters = as.numeric(fitted_hw_full)
)

# Ubah ke long format untuk ggplot
df_long <- df_plot %>%
  pivot_longer(cols = c("Actual", "SARIMA", "HoltWinters"),
               names_to = "Series",
               values_to = "Temperature")

# Plot dengan gaya modern
ggplot(df_long, aes(x = Date, y = Temperature, color = Series, linetype = Series)) +
  geom_line(size = 1, na.rm = TRUE) +
  scale_color_manual(values = c(
    "Actual" = "#1B1B1B",      # hitam pekat untuk aktual
    "SARIMA" = "#0072B2",      # biru lembut
    "HoltWinters" = "hotpink"  # oranye hangat
  )) +
  scale_linetype_manual(values = c(
    "Actual" = "solid",
    "SARIMA" = "solid",
    "HoltWinters" = "solid"
  )) +
  labs(
    title = "Perbandingan Hasil Fitted Model SARIMA dan Holt-Winters",
    subtitle = "Data Suhu Permukaan Global Bulanan (1941–2025)",
    x = "Tahun",
    y = "Suhu Permukaan (°C)"
  ) +
  theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(face = "bold", size = 14),
    plot.subtitle = element_text(color = "gray30", size = 11),
    legend.position = "bottom",
    legend.title = element_blank(),
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank(),
    panel.grid.major.y = element_line(color = "gray85")
  )



library(ggplot2)
library(dplyr)
library(tidyr)

# Buat tanggal sesuai panjang data
dates <- seq(as.Date("1941-12-01"), by = "month", length.out = length(temp_ts))

# Samakan panjang fitted SARIMA dan HW dengan data asli
fitted_sarima_full <- c(rep(NA, length(temp_ts) - length(fitted_sarima)), fitted_sarima)
fitted_hw_full     <- c(rep(NA, length(temp_ts) - length(fitted_hw)), fitted_hw)

# Hitung MAPE untuk kedua model (abaikan NA)
mape_sarima <- mean(abs((temp_ts - fitted_sarima_full) / temp_ts), na.rm = TRUE) * 100
mape_hw     <- mean(abs((temp_ts - fitted_hw_full) / temp_ts), na.rm = TRUE) * 100

# Gabungkan ke dalam satu data frame
df_plot <- data.frame(
  Date = dates,
  Actual = as.numeric(temp_ts),
  SARIMA = as.numeric(fitted_sarima_full),
  HoltWinters = as.numeric(fitted_hw_full)
)

# Ubah ke long format untuk ggplot
df_long <- df_plot %>%
  pivot_longer(cols = c("Actual", "SARIMA", "HoltWinters"),
               names_to = "Series",
               values_to = "Temperature")

# Plot dengan gaya modern + tampilkan nilai MAPE
ggplot(df_long, aes(x = Date, y = Temperature, color = Series, linetype = Series)) +
  geom_line(size = 1, na.rm = TRUE) +
  scale_color_manual(values = c(
    "Actual" = "#1B1B1B",      # hitam pekat untuk aktual
    "SARIMA" = "#0072B2",      # biru lembut
    "HoltWinters" = "hotpink"  # pink cerah
  )) +
  scale_linetype_manual(values = c(
    "Actual" = "solid",
    "SARIMA" = "solid",
    "HoltWinters" = "solid"
  )) +
  labs(
    title = "Perbandingan Hasil Fitted Model SARIMA dan Holt-Winters",
    subtitle = paste0(
      "Data Suhu Permukaan Global Bulanan (1941–2025)\n",
      "MAPE SARIMA: ", round(mape_sarima, 2), "% | ",
      "MAPE Holt-Winters: ", round(mape_hw, 2), "%"
    ),
    x = "Tahun",
    y = "Suhu Permukaan (°C)"
  ) +
  theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(face = "bold", size = 14),
    plot.subtitle = element_text(color = "gray30", size = 11),
    legend.position = "bottom",
    legend.title = element_blank(),
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank(),
    panel.grid.major.y = element_line(color = "gray85")
  )
