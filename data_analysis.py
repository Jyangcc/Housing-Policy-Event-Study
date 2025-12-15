import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from matplotlib import rcParams
import warnings

warnings.filterwarnings('ignore')

# === 設定中文字體 (Mac) ===
rcParams['font.sans-serif'] = ['Heiti TC', 'PingFang TC', 'Arial Unicode MS', 'sans-serif']
rcParams['axes.unicode_minus'] = False

# === 1. 讀取與整理資料 ===
print("正在讀取資料並進行實驗...")
est_data = pd.read_excel('估計期資料.xlsx')
event_data = pd.read_excel('事件期資料.xlsx')
event_date_str = '2024-09-20'

# 轉換單位與格式
for df in [est_data, event_data]:
    df['報酬率-Ln'] = df['報酬率-Ln'] / 100
    df['大盤報酬率-Ln'] = df['大盤報酬率-Ln'] / 100
    df['年月日'] = pd.to_datetime(df['年月日'])

# 製作矩陣 (Rows=日期, Cols=股票)
est_pivot = est_data.pivot(index='年月日', columns='名稱', values='報酬率-Ln')
event_pivot = event_data.pivot(index='年月日', columns='名稱', values='報酬率-Ln')

# ==========================================
# 🧪 實驗一：相關係數矩陣 (證明系統性崩跌)
# ==========================================
corr_est = est_pivot.corr()
corr_event = event_pivot.corr()

# 計算平均相關係數
mask = np.tril(np.ones_like(corr_est, dtype=bool), k=-1)
avg_corr_est = corr_est.where(mask).stack().mean()
avg_corr_event = corr_event.where(mask).stack().mean()

fig, axes = plt.subplots(1, 2, figsize=(20, 8))
sns.heatmap(corr_est, ax=axes[0], cmap='RdBu_r', center=0, vmin=-1, vmax=1)
axes[0].set_title(f'估計期 (平時) 相關性\n平均相關係數: {avg_corr_est:.3f}', fontsize=14, fontweight='bold')
sns.heatmap(corr_event, ax=axes[1], cmap='RdBu_r', center=0, vmin=-1, vmax=1)
axes[1].set_title(f'事件期 (打房後) 相關性\n平均相關係數: {avg_corr_event:.3f}', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('exp1_correlation_shift.png', dpi=300)
print(f"實驗一完成: 平均相關係數從 {avg_corr_est:.3f} 變成 {avg_corr_event:.3f}")

# ==========================================
# 🧪 實驗二：風險(Beta) vs 跌幅(CAR) (證明無差別殺盤)
# ==========================================
# 1. 計算每檔股票的 Beta (估計期)
betas = {}
for stock in est_pivot.columns:
    y = est_data[est_data['名稱'] == stock]['報酬率-Ln']
    x = est_data[est_data['名稱'] == stock]['大盤報酬率-Ln']
    if len(y) > 0:
        slope, _, _, _, _ = stats.linregress(x, y)
        betas[stock] = slope

# 2. 計算事件後一週累積異常報酬 (CAR 0,5)
# 簡易算法：取事件後 6 個交易日的總報酬
target_dates = sorted(event_data[event_data['年月日'] >= event_date_str]['年月日'].unique())[:6]
car_data = []

market_ret = event_data[event_data['年月日'].isin(target_dates)][['年月日','大盤報酬率-Ln']].drop_duplicates().set_index('年月日')

for stock, beta in betas.items():
    stock_ret = event_data[(event_data['名稱'] == stock) & (event_data['年月日'].isin(target_dates))].set_index('年月日')['報酬率-Ln']
    if len(stock_ret) == 6: # 只計算資料完整的
        expected = beta * market_ret['大盤報酬率-Ln']
        ar = stock_ret - expected
        car = ar.sum() * 100
        car_data.append({'Stock': stock, 'Beta': beta, 'CAR': car})

df_exp2 = pd.DataFrame(car_data)

plt.figure(figsize=(10, 6))
plt.scatter(df_exp2['Beta'], df_exp2['CAR'], color='darkblue')
corr = df_exp2['Beta'].corr(df_exp2['CAR'])
plt.annotate(f'R^2 = {corr**2:.3f}', xy=(0.05, 0.95), xycoords='axes fraction', fontsize=12, ha='left', va='top',
             bbox=dict(boxstyle='round,pad=0.3', fc='yellow', alpha=0.5))
plt.title('實驗二：風險與災情 (Beta vs CAR[0,5])', fontsize=14, fontweight='bold')
plt.xlabel('估計期 Beta (系統性風險)', fontsize=12)
plt.ylabel('事件後一週累積異常報酬 (%)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.savefig('exp2_beta_vs_crash.png', dpi=300)
print("實驗二完成: 檢查 Beta 與 CAR 的散佈圖")

# ==========================================
# 🧪 實驗三：恐慌指數 (CSSD)
# ==========================================
# CSSD: Cross-Sectional Standard Deviation (每一天股票間的差異程度)
full_pivot = pd.concat([est_pivot.iloc[-10:], event_pivot]) # 取事件前10天+事件期
cssd = full_pivot.std(axis=1) * 100

plt.figure(figsize=(12, 6))
plt.plot(cssd.index, cssd.values, marker='o', color='purple', linewidth=2)
plt.axvline(pd.Timestamp(event_date_str), color='red', linestyle='--', linewidth=2, label='打房宣告 (9/20)')
# plot x ticks rotated 45 degrees
plt.xticks(rotation=45)

plt.title('實驗三：市場恐慌指數 (報酬率橫斷面標準差)', fontsize=14, fontweight='bold')
plt.ylabel('個股報酬率標準差 (%)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('exp3_panic_index.png', dpi=300)
print("實驗三完成: 檢查恐慌指數走勢")

print("\n所有實驗圖表已儲存！")

# ==========================================
# 🧪 實驗四：資訊洩漏測試 (累積AAR走勢)
# ==========================================
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# 計算每檔股票的AR
ar_by_stock = {}
for stock in est_pivot.columns:
    stock_data = event_data[event_data['名稱'] == stock].copy()
    if len(stock_data) > 0 and stock in betas:
        beta = betas[stock]
        # 取得alpha (簡化: 假設為0,或用估計期算)
        expected = beta * stock_data['大盤報酬率-Ln'].values
        ar = stock_data['報酬率-Ln'].values - expected
        ar_by_stock[stock] = pd.Series(ar, index=stock_data['年月日'].values)

# 轉成DataFrame
ar_df = pd.DataFrame(ar_by_stock)
aar = ar_df.mean(axis=1) * 100  # 每日AAR
caar = aar.cumsum()  # 累積AAR

# 繪圖
fig, ax = plt.subplots(figsize=(12, 6))
dates = pd.to_datetime(caar.index)
ax.plot(dates, caar.values, marker='o', linewidth=2.5, color='darkred')
ax.axvline(pd.Timestamp(event_date_str), color='blue', linestyle='--', linewidth=2, label='打房日 (9/20)')
ax.axhline(0, color='black', linestyle='-', linewidth=0.5)
ax.fill_between(dates, 0, caar.values, where=(caar.values < 0), color='red', alpha=0.3)
ax.fill_between(dates, 0, caar.values, where=(caar.values >= 0), color='green', alpha=0.3)

# 標註關鍵點
pre_event_caar = caar[caar.index < event_date_str].iloc[-1]
ax.annotate(f'事件前累積: {pre_event_caar:.2f}%', 
            xy=(dates[caar.index < event_date_str][-1], pre_event_caar),
            xytext=(10, 20), textcoords='offset points',
            bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
            arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

ax.set_title('實驗四：資訊洩漏測試 - 累積異常報酬走勢', fontsize=14, fontweight='bold')
ax.set_ylabel('累積平均異常報酬 (%)', fontsize=12)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('exp4_information_leakage.png', dpi=300)
print(f"實驗四完成: 事件前CAAR = {pre_event_caar:.2f}%")

# ==========================================
# 🧪 實驗五：贏家與輸家排行榜
# ==========================================

# 計算每檔股票的CAR (事件窗口 -1 to +5)
winner_loser = []
event_window = event_data[
    (event_data['年月日'] >= pd.Timestamp(event_date_str) - pd.Timedelta(days=1)) &
    (event_data['年月日'] <= pd.Timestamp(event_date_str) + pd.Timedelta(days=7))
]

for stock in est_pivot.columns:
    stock_data = event_window[event_window['名稱'] == stock]
    if len(stock_data) >= 5 and stock in betas:
        beta = betas[stock]
        expected = beta * stock_data['大盤報酬率-Ln']
        ar = stock_data['報酬率-Ln'] - expected
        car = ar.sum() * 100
        winner_loser.append({
            '股票': stock,
            'Beta': beta,
            'CAR(%)': car,
            '代號': event_data[event_data['名稱'] == stock]['代號'].iloc[0]
        })

wl_df = pd.DataFrame(winner_loser).sort_values('CAR(%)')

# 視覺化
fig, ax = plt.subplots(figsize=(12, 10))
colors = ['darkred' if x < 0 else 'darkgreen' for x in wl_df['CAR(%)'].values]
bars = ax.barh(range(len(wl_df)), wl_df['CAR(%)'].values, color=colors, alpha=0.7)

# 標註前5慘與前5強
for i, (idx, row) in enumerate(wl_df.head(5).iterrows()):
    ax.text(row['CAR(%)'] - 0.5, i, f"{row['股票']}\n({row['代號']})", 
            ha='right', va='center', fontsize=9, fontweight='bold')

for i, (idx, row) in enumerate(wl_df.tail(5).iterrows()):
    ax.text(row['CAR(%)'] + 0.5, len(wl_df) - 5 + i, f"{row['股票']}\n({row['代號']})", 
            ha='left', va='center', fontsize=9, fontweight='bold')

ax.axvline(0, color='black', linewidth=1)
ax.set_xlabel('累積異常報酬 CAR (%)', fontsize=12)
ax.set_title('實驗五：贏家與輸家排行榜\n(事件窗口 -1 to +5)', fontsize=14, fontweight='bold')
ax.set_yticks([])
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('exp5_winner_loser.png', dpi=300)

print("\n=== 最慘前5名 ===")
print(wl_df.head(5)[['股票', '代號', 'CAR(%)', 'Beta']])
print("\n=== 最強前5名 ===")
print(wl_df.tail(5)[['股票', '代號', 'CAR(%)', 'Beta']])

# ==========================================
# 🧪 實驗七：公司規模效應 (Size Effect)
# ==========================================

# 如果有市值資料,或用Beta當代理變數
df_exp7 = df_exp2.copy()
df_exp7['規模分組'] = pd.qcut(df_exp7['Beta'], q=3, labels=['小型股', '中型股', '大型股'])

# 計算各組的平均CAR
group_stats = df_exp7.groupby('規模分組')['CAR'].agg(['mean', 'std', 'count'])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左圖: 箱型圖
df_exp7.boxplot(column='CAR', by='規模分組', ax=axes[0])
axes[0].set_title('實驗七：不同規模股票的災情分布', fontsize=12, fontweight='bold')
axes[0].set_xlabel('公司規模 (依Beta分組)', fontsize=11)
axes[0].set_ylabel('CAR (%)', fontsize=11)
axes[0].axhline(0, color='red', linestyle='--', linewidth=1)
plt.sca(axes[0])
plt.xticks(rotation=0)

# 右圖: 柱狀圖
axes[1].bar(group_stats.index, group_stats['mean'], 
            yerr=group_stats['std'], capsize=5,
            color=['lightblue', 'skyblue', 'steelblue'], alpha=0.8)
axes[1].axhline(0, color='red', linestyle='--', linewidth=1)
axes[1].set_title('各組平均CAR (± 標準差)', fontsize=12, fontweight='bold')
axes[1].set_ylabel('平均CAR (%)', fontsize=11)
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('exp7_size_effect.png', dpi=300)
print("\n=== 規模分組統計 ===")
print(group_stats)

# ==========================================
# 🧪 實驗十：反事實分析 (Counterfactual Simulation)
# ==========================================

# 用估計期的報酬率分布來模擬「正常情況」
np.random.seed(42)
n_simulations = 1000
event_days = 6  # 事件後6天

# 取得實際的事件期AAR
actual_aar_event = aar[aar.index >= event_date_str].iloc[:event_days].values

# 蒙地卡羅模擬
simulated_paths = []
for _ in range(n_simulations):
    # 從估計期隨機抽樣
    random_days = np.random.choice(len(est_pivot), size=event_days, replace=True)
    sim_aar = est_pivot.iloc[random_days].mean(axis=1).values * 100
    simulated_paths.append(sim_aar.cumsum())

simulated_paths = np.array(simulated_paths)

# 繪圖
plt.figure(figsize=(12, 6))

# 畫模擬路徑 (半透明)
for path in simulated_paths[:100]:  # 只畫100條避免太亂
    plt.plot(range(event_days), path, color='gray', alpha=0.05)

# 畫信賴區間
percentile_5 = np.percentile(simulated_paths, 5, axis=0)
percentile_95 = np.percentile(simulated_paths, 95, axis=0)
plt.fill_between(range(event_days), percentile_5, percentile_95, 
                 color='lightblue', alpha=0.5, label='90% 信賴區間')

# 畫實際路徑
actual_cumsum = actual_aar_event.cumsum()
plt.plot(range(event_days), actual_cumsum, 
         color='red', linewidth=3, marker='o', label='實際走勢', zorder=10)

plt.title('實驗十：反事實分析 - 「如果沒有打房」的模擬', 
          fontsize=14, fontweight='bold')
plt.xlabel('事件後天數', fontsize=12)
plt.ylabel('累積AAR (%)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.axhline(0, color='black', linewidth=0.5)
plt.tight_layout()
plt.savefig('exp10_monte_carlo.png', dpi=300)

# 計算p值 (實際情況出現的機率)
final_actual = actual_cumsum[-1]
final_simulated = simulated_paths[:, -1]
p_value = (final_simulated <= final_actual).sum() / n_simulations

print(f"\n反事實分析結果:")
print(f"  實際累積跌幅: {final_actual:.2f}%")
print(f"  模擬的90%區間: [{percentile_5[-1]:.2f}%, {percentile_95[-1]:.2f}%]")
print(f"  p值 (極端程度): {p_value:.4f}")
print(f"  結論: 這次{'非常極端!' if p_value < 0.05 else '在正常範圍內'}")
