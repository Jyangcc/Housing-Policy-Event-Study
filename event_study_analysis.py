"""
事件研究法分析 - 第七波打房政策對營建類股影響
事件日: 2024年9月20日
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib import rcParams
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


rcParams['font.sans-serif'] = ['Heiti TC', 'PingFang TC', 'Arial Unicode MS', 'sans-serif']
rcParams['axes.unicode_minus'] = False # 解決負號顯示為方塊的問題
# ----------------

class EventStudyAnalysis:
    def __init__(self, estimation_file, event_file, event_date='2024/09/20'):
        """
        初始化事件研究分析
        
        Parameters:
        -----------
        estimation_file : str
            估計期資料檔案路徑
        event_file : str
            事件期資料檔案路徑
        event_date : str
            事件日期
        """
        self.event_date = event_date
        
        # 讀取資料
        print("讀取資料中...")
        self.est_data = pd.read_excel(estimation_file)
        self.event_data = pd.read_excel(event_file)
        
        # 注意: 資料中的報酬率是百分比形式 (例如 -4.2154 代表 -4.2154%)
        # 需要轉換為小數形式
        self.est_data['報酬率-Ln'] = self.est_data['報酬率-Ln'] / 100
        self.est_data['大盤報酬率-Ln'] = self.est_data['大盤報酬率-Ln'] / 100
        self.event_data['報酬率-Ln'] = self.event_data['報酬率-Ln'] / 100
        self.event_data['大盤報酬率-Ln'] = self.event_data['大盤報酬率-Ln'] / 100
        
        # 轉換日期格式
        self.est_data['年月日'] = pd.to_datetime(self.est_data['年月日'])
        self.event_data['年月日'] = pd.to_datetime(self.event_data['年月日'])
        
        # 排序資料
        self.est_data = self.est_data.sort_values(['代號', '年月日'])
        self.event_data = self.event_data.sort_values(['代號', '年月日'])
        
        # 獲取股票列表
        self.stocks = self.est_data['代號'].unique()
        self.n_stocks = len(self.stocks)
        
        print(f"總共 {self.n_stocks} 檔營建類股")
        print(f"估計期資料筆數: {len(self.est_data)}")
        print(f"事件期資料筆數: {len(self.event_data)}")
        
        # 儲存結果
        self.regression_results = {}
        self.ar_results = None
        self.aar_results = None
        self.caar_results = None
        
    def estimate_market_model(self):
        """
        使用最小平方法估計市場模型
        Ri,t = αi + βi*Rm,t + εi,t
        """
        print("\n估計市場模型參數...")
        
        for stock in self.stocks:
            # 取得該股票的估計期資料
            stock_data = self.est_data[self.est_data['代號'] == stock].copy()
            
            # 準備迴歸變數
            y = stock_data['報酬率-Ln'].values  # 個股報酬率
            X = stock_data['大盤報酬率-Ln'].values  # 市場報酬率
            
            # 加入截距項
            X_with_const = np.column_stack([np.ones(len(X)), X])
            
            # 最小平方法估計
            params = np.linalg.lstsq(X_with_const, y, rcond=None)[0]
            alpha_i = params[0]
            beta_i = params[1]
            
            # 計算殘差
            y_pred = alpha_i + beta_i * X
            residuals = y - y_pred
            
            # 計算殘差標準差
            sigma_i = np.std(residuals, ddof=2)
            
            # 儲存結果
            stock_name = stock_data['名稱'].iloc[0]
            self.regression_results[stock] = {
                '名稱': stock_name,
                'alpha': alpha_i,
                'beta': beta_i,
                'sigma': sigma_i,
                'n_obs': len(stock_data)
            }
        
        # 建立迴歸結果DataFrame
        reg_df = pd.DataFrame(self.regression_results).T
        print("\n市場模型估計結果 (前10檔):")
        print(reg_df.head(10))
        
        return reg_df
    
    def calculate_abnormal_returns(self):
        """
        計算異常報酬率 (AR)
        AR_i,t = R_i,t - (α_i + β_i * R_m,t)
        """
        print("\n計算異常報酬率...")
        
        # 建立事件期相對日期
        event_date_dt = pd.to_datetime(self.event_date)
        self.event_data['事件相對日'] = (self.event_data['年月日'] - event_date_dt).dt.days
        
        ar_list = []
        
        for stock in self.stocks:
            # 取得該股票的事件期資料
            stock_data = self.event_data[self.event_data['代號'] == stock].copy()
            
            # 取得估計的參數
            alpha_i = self.regression_results[stock]['alpha']
            beta_i = self.regression_results[stock]['beta']
            
            # 計算預期報酬率
            expected_return = alpha_i + beta_i * stock_data['大盤報酬率-Ln']
            
            # 計算異常報酬率
            stock_data['AR'] = stock_data['報酬率-Ln'] - expected_return
            
            ar_list.append(stock_data[['代號', '名稱', '年月日', '事件相對日', 'AR']])
        
        self.ar_results = pd.concat(ar_list, ignore_index=True)
        
        print("異常報酬率計算完成")
        return self.ar_results
    
    def calculate_average_abnormal_returns(self):
        """
        計算平均異常報酬率 (AAR)
        AAR_t = (1/N) * Σ AR_i,t
        """
        print("\n計算平均異常報酬率...")
        
        # 按事件相對日分組計算AAR
        aar_data = []
        
        for event_day in sorted(self.ar_results['事件相對日'].unique()):
            day_data = self.ar_results[self.ar_results['事件相對日'] == event_day]
            
            # 計算AAR
            aar = day_data['AR'].mean()
            
            # 計算橫斷面標準差
            std_cross = day_data['AR'].std(ddof=1)
            
            # 計算AAR的標準誤
            se_aar = std_cross / np.sqrt(self.n_stocks)
            
            # 計算t統計量
            t_stat = aar / se_aar if se_aar > 0 else 0
            
            # 計算p值 (雙尾檢定)
            p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=self.n_stocks-1))
            
            aar_data.append({
                '事件相對日': event_day,
                'AAR': aar,
                'AAR_pct': aar * 100,  # 轉換為百分比
                't_value': t_stat,
                'p_value': p_value,
                '顯著性': self._get_significance(p_value)
            })
        
        self.aar_results = pd.DataFrame(aar_data)
        
        print("\n平均異常報酬率 (AAR):")
        print(self.aar_results)
        
        return self.aar_results
    
    def calculate_cumulative_aar(self):
        """
        計算累積平均異常報酬率 (CAAR)
        """
        print("\n計算累積平均異常報酬率...")
        
        # 計算不同窗口的CAAR
        windows = [
            (-5, 0),   # 事件前5日至事件日
            (-2, 0),   # 事件前2日至事件日
            (-1, 1),   # 事件前1日至事件後1日
            (0, 2),    # 事件日至事件後2日
            (0, 5),    # 事件日至事件後5日
            (-5, 5)    # 事件前5日至事件後5日
        ]
        
        caar_data = []
        
        for start, end in windows:
            # 選取窗口內的資料
            window_data = self.ar_results[
                (self.ar_results['事件相對日'] >= start) & 
                (self.ar_results['事件相對日'] <= end)
            ]
            
            # 計算每檔股票的CAR
            car_by_stock = window_data.groupby('代號')['AR'].sum()
            
            # 計算CAAR
            caar = car_by_stock.mean()
            
            # 計算橫斷面標準差
            std_cross = car_by_stock.std(ddof=1)
            
            # 計算CAAR的標準誤
            se_caar = std_cross / np.sqrt(self.n_stocks)
            
            # 計算t統計量
            t_stat = caar / se_caar if se_caar > 0 else 0
            
            # 計算p值
            p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=self.n_stocks-1))
            
            caar_data.append({
                '事件窗口': f"({start}, {end})",
                'CAAR': caar,
                'CAAR_pct': caar * 100,  # 轉換為百分比
                't_value': t_stat,
                'p_value': p_value,
                '顯著性': self._get_significance(p_value)
            })
        
        self.caar_results = pd.DataFrame(caar_data)
        
        print("\n累積平均異常報酬率 (CAAR):")
        print(self.caar_results)
        
        return self.caar_results
    
    def _get_significance(self, p_value):
        """根據p值返回顯著性標記"""
        if p_value < 0.001:
            return '***'
        elif p_value < 0.01:
            return '**'
        elif p_value < 0.05:
            return '*'
        else:
            return ''
    
    def plot_results(self, save_path='./outputs/'): # 記得這裡路徑要用新的 ./outputs/
        """繪製結果圖表"""
        print("\n繪製圖表...")
        
        # 1. 先設定樣式 (這會重置字體)
        plt.style.use('seaborn-v0_8-darkgrid')
        
        # 2. === 關鍵修改：在設定樣式 "之後" 再指定中文字體 ===
        # Mac 專用字體設定
        plt.rcParams['font.sans-serif'] = ['Heiti TC', 'PingFang TC', 'Arial Unicode MS', 'sans-serif']
        plt.rcParams['axes.unicode_minus'] = False
        # ===============================================
        
        # 圖1: AAR和CAAR隨時間變化
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # ... (後面的程式碼不用動)
        
        # 繪製AAR
        x = self.aar_results['事件相對日']
        y_aar = self.aar_results['AAR_pct']
        
        ax1.bar(x, y_aar, color=['red' if val < 0 else 'green' for val in y_aar], 
                alpha=0.7, edgecolor='black')
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax1.axvline(x=0, color='blue', linestyle='--', linewidth=2, label='事件日 (9/20)')
        ax1.set_xlabel('事件相對日', fontsize=12)
        ax1.set_ylabel('AAR (%)', fontsize=12)
        ax1.set_title('平均異常報酬率 (AAR) - 第七波打房政策', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 計算累積AAR用於第二個圖
        cumulative_aar = self.aar_results.sort_values('事件相對日')['AAR_pct'].cumsum()
        
        # 繪製累積AAR
        ax2.plot(x, cumulative_aar, marker='o', linewidth=2, markersize=6, 
                color='darkblue', label='CAAR')
        ax2.fill_between(x, 0, cumulative_aar, alpha=0.3, 
                         color=['red' if val < 0 else 'green' for val in cumulative_aar])
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax2.axvline(x=0, color='blue', linestyle='--', linewidth=2, label='事件日 (9/20)')
        ax2.set_xlabel('事件相對日', fontsize=12)
        ax2.set_ylabel('CAAR (%)', fontsize=12)
        ax2.set_title('累積平均異常報酬率 (CAAR)', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{save_path}event_study_results.png', dpi=300, bbox_inches='tight')
        print(f"圖表已儲存至: {save_path}event_study_results.png")
        plt.close()
        
        # ... (前面是圖1的程式碼) ...

        # 圖2: 不同窗口的CAAR比較
        fig, ax = plt.subplots(figsize=(10, 6))
        
        windows = self.caar_results['事件窗口'].values
        caar_values = self.caar_results['CAAR_pct'].values
        colors = ['red' if val < 0 else 'green' for val in caar_values]
        
        bars = ax.barh(windows, caar_values, color=colors, alpha=0.7, edgecolor='black')
        
        # === 新增這一段：解決文字重疊 ===
        # 取得目前數據中的最小值與最大值
        min_val = min(caar_values)
        max_val = max(caar_values)
        
        # 設定緩衝區 (Padding)：取最小值的 25% 當作額外空間
        # 這樣左邊就會多出一塊空白，讓 "-10.18% ***" 有地方放
        pad_left = abs(min_val) * 0.25 if min_val < 0 else 5
        pad_right = abs(max_val) * 0.25 if max_val > 0 else 5
        
        # 設定 X 軸的顯示範圍
        ax.set_xlim(left=min_val - pad_left, right=max_val + pad_right)
        # ============================

        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        ax.set_xlabel('CAAR (%)', fontsize=12)
        ax.set_ylabel('事件窗口', fontsize=12)
        ax.set_title('不同窗口的累積平均異常報酬率 (CAAR)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        # 在柱狀圖上標註數值和顯著性
        for i, (bar, val, sig) in enumerate(zip(bars, caar_values, self.caar_results['顯著性'])):
            x_pos = val + (0.1 if val > 0 else -0.1)
            ax.text(x_pos, bar.get_y() + bar.get_height()/2, 
                   f'{val:.2f}% {sig}',
                   ha='left' if val > 0 else 'right', 
                   va='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{save_path}caar_windows.png', dpi=300, bbox_inches='tight')
        print(f"圖表已儲存至: {save_path}caar_windows.png")
        plt.close()
    
    def generate_report(self, save_path='/home/claude/'):
        """生成分析報告"""
        print("\n生成分析報告...")
        
        report = []
        report.append("=" * 80)
        report.append("事件研究分析報告")
        report.append("第七波打房政策對營建類股股價影響")
        report.append("=" * 80)
        report.append(f"\n事件日期: {self.event_date}")
        report.append(f"分析股票數: {self.n_stocks} 檔")
        report.append(f"估計期: {self.est_data['年月日'].min().strftime('%Y/%m/%d')} ~ {self.est_data['年月日'].max().strftime('%Y/%m/%d')}")
        report.append(f"事件期: {self.event_data['年月日'].min().strftime('%Y/%m/%d')} ~ {self.event_data['年月日'].max().strftime('%Y/%m/%d')}")
        
        report.append("\n" + "-" * 80)
        report.append("一、市場模型估計結果摘要")
        report.append("-" * 80)
        
        reg_df = pd.DataFrame(self.regression_results).T
        report.append(f"\n平均 Beta: {reg_df['beta'].mean():.4f}")
        report.append(f"Beta 標準差: {reg_df['beta'].std():.4f}")
        report.append(f"平均 Alpha: {reg_df['alpha'].mean():.6f}")
        
        report.append("\n" + "-" * 80)
        report.append("二、平均異常報酬率 (AAR) 檢定結果")
        report.append("-" * 80)
        
        # 顯示顯著的AAR
        sig_aar = self.aar_results[self.aar_results['p_value'] < 0.05]
        if len(sig_aar) > 0:
            report.append("\n統計顯著的平均異常報酬率 (p < 0.05):")
            for _, row in sig_aar.iterrows():
                report.append(f"  t={int(row['事件相對日']):+d}: AAR={row['AAR_pct']:.4f}%, "
                            f"t-value={row['t_value']:.4f}, p={row['p_value']:.4f} {row['顯著性']}")
        else:
            report.append("\n無統計顯著的平均異常報酬率")
        
        report.append("\n" + "-" * 80)
        report.append("三、累積平均異常報酬率 (CAAR) 檢定結果")
        report.append("-" * 80)
        
        report.append("\n各窗口的CAAR:")
        for _, row in self.caar_results.iterrows():
            report.append(f"  窗口 {row['事件窗口']}: CAAR={row['CAAR_pct']:.4f}%, "
                        f"t-value={row['t_value']:.4f}, p={row['p_value']:.4f} {row['顯著性']}")
        
        report.append("\n" + "-" * 80)
        report.append("四、研究結論")
        report.append("-" * 80)
        
        # 分析結論
        significant_windows = self.caar_results[self.caar_results['p_value'] < 0.05]
        
        if len(significant_windows) > 0:
            negative_caar = significant_windows[significant_windows['CAAR'] < 0]
            if len(negative_caar) > 0:
                report.append("\n研究發現:")
                report.append("1. 第七波打房政策對營建類股產生顯著的負向異常報酬")
                report.append(f"2. 在 {len(negative_caar)} 個事件窗口中觀察到顯著的負向CAAR")
                
                # 找出最顯著的負向CAAR
                most_sig = negative_caar.loc[negative_caar['p_value'].idxmin()]
                report.append(f"3. 最顯著的負向影響出現在窗口 {most_sig['事件窗口']}, "
                            f"CAAR = {most_sig['CAAR_pct']:.4f}% (p < {most_sig['p_value']:.3f})")
                
                report.append("\n這些結果支持假說: 第七波打房政策的通過對營建股股價產生負面影響")
            else:
                report.append("\n研究發現顯著的異常報酬,但方向為正")
        else:
            report.append("\n研究未發現統計顯著的異常報酬")
        
        report.append("\n" + "=" * 80)
        
        # 儲存報告
        report_text = '\n'.join(report)
        with open(f'{save_path}analysis_report.txt', 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(report_text)
        print(f"\n報告已儲存至: {save_path}analysis_report.txt")
        
        return report_text
    
    def export_results(self, save_path='/home/claude/'):
        """匯出結果至Excel"""
        print("\n匯出結果...")
        
        with pd.ExcelWriter(f'{save_path}event_study_results.xlsx', engine='openpyxl') as writer:
            # 市場模型估計結果
            reg_df = pd.DataFrame(self.regression_results).T
            reg_df.to_excel(writer, sheet_name='市場模型參數')
            
            # AAR結果
            self.aar_results.to_excel(writer, sheet_name='AAR', index=False)
            
            # CAAR結果
            self.caar_results.to_excel(writer, sheet_name='CAAR', index=False)
            
            # 每檔股票的AR
            ar_pivot = self.ar_results.pivot_table(
                values='AR', 
                index='事件相對日', 
                columns='代號'
            )
            ar_pivot.to_excel(writer, sheet_name='個股AR')
        
        print(f"結果已匯出至: {save_path}event_study_results.xlsx")
    
    def run_analysis(self, output_path='/home/claude/'):
        """執行完整分析流程"""
        print("\n" + "="*80)
        print("開始事件研究分析")
        print("="*80)
        
        # 1. 估計市場模型
        self.estimate_market_model()
        
        # 2. 計算異常報酬率
        self.calculate_abnormal_returns()
        
        # 3. 計算平均異常報酬率
        self.calculate_average_abnormal_returns()
        
        # 4. 計算累積平均異常報酬率
        self.calculate_cumulative_aar()
        
        # 5. 繪製圖表
        self.plot_results(output_path)
        
        # 6. 生成報告
        self.generate_report(output_path)
        
        # 7. 匯出結果
        self.export_results(output_path)
        
        print("\n" + "="*80)
        print("分析完成!")
        print("="*80)


if __name__ == "__main__":
    # 執行分析
    analysis = EventStudyAnalysis(
        estimation_file='估計期資料.xlsx',
        event_file='事件期資料.xlsx',
        event_date='2024/09/20'
    )
    
    # 執行完整分析
    analysis.run_analysis(output_path='outputs/')
    
