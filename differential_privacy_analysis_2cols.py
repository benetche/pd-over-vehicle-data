import pandas as pd
import numpy as np
from scipy import stats
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class DifferentialPrivacyAnalyzer2Cols:
    """
    Classe para aplicar privacidade diferencial em 2 colunas específicas
    e gerar relatório detalhado
    """
    
    def __init__(self, csv_path):
        """
        Inicializa o analisador carregando os dados
        
        Args:
            csv_path: Caminho para o arquivo CSV
        """
        self.csv_path = csv_path
        self.df = None
        self.df_cleaned = None
        self.selected_columns = ['SPEED', 'BAROMETRIC_PRESSURE(KPA)']
        
    def load_data(self):
        """Carrega e faz limpeza inicial dos dados"""
        print("Carregando dados...")
        self.df = pd.read_csv(self.csv_path)
        print(f"Dados carregados: {self.df.shape[0]} linhas, {self.df.shape[1]} colunas")
        
        # Limpeza básica
        self.df_cleaned = self.df.copy()
        
        # Verificar se as colunas existem
        for col in self.selected_columns:
            if col not in self.df_cleaned.columns:
                print(f"AVISO: Coluna {col} não encontrada no dataset")
        
        print(f"\nColunas selecionadas para análise:")
        print(f"  1. SPEED (Altamente Sensível)")
        print(f"  2. BAROMETRIC_PRESSURE(KPA) (Menos Sensível)")
        
    def exploratory_data_analysis(self):
        """
        Realiza análise exploratória completa dos dados originais
        """
        print("\n" + "="*80)
        print("ANÁLISE EXPLORATÓRIA DOS DADOS ORIGINAIS")
        print("="*80)
        
        eda_results = {}
        
        for col in self.selected_columns:
            if col not in self.df_cleaned.columns:
                continue
                
            data = self.df_cleaned[col].dropna()
            
            if len(data) == 0:
                continue
            
            print(f"\n--- Análise de {col} ---")
            print(f"Total de registros: {len(data):,}")
            print(f"Valores ausentes: {self.df_cleaned[col].isna().sum():,}")
            
            # Estatísticas descritivas
            stats_dict = {
                'mean': np.mean(data),
                'median': np.median(data),
                'std': np.std(data),
                'min': np.min(data),
                'max': np.max(data),
                'q25': np.percentile(data, 25),
                'q75': np.percentile(data, 75),
                'iqr': np.percentile(data, 75) - np.percentile(data, 25),
                'skewness': stats.skew(data),
                'kurtosis': stats.kurtosis(data),
                'range': np.max(data) - np.min(data),
                'cv': np.std(data) / np.mean(data) if np.mean(data) != 0 else 0  # Coeficiente de variação
            }
            
            eda_results[col] = stats_dict
            
            print(f"\nEstatísticas Descritivas:")
            print(f"  Média: {stats_dict['mean']:.4f}")
            print(f"  Mediana: {stats_dict['median']:.4f}")
            print(f"  Desvio Padrão: {stats_dict['std']:.4f}")
            print(f"  Min: {stats_dict['min']:.4f}")
            print(f"  Max: {stats_dict['max']:.4f}")
            print(f"  Q1 (25%): {stats_dict['q25']:.4f}")
            print(f"  Q3 (75%): {stats_dict['q75']:.4f}")
            print(f"  IQR: {stats_dict['iqr']:.4f}")
            print(f"  Range: {stats_dict['range']:.4f}")
            print(f"  Coeficiente de Variação: {stats_dict['cv']:.4f}")
            print(f"  Assimetria (Skewness): {stats_dict['skewness']:.4f}")
            print(f"  Curtose (Kurtosis): {stats_dict['kurtosis']:.4f}")
            
            # Análise de distribuição
            print(f"\nAnálise de Distribuição:")
            print(f"  Valores únicos: {data.nunique():,}")
            print(f"  Valores zerados: {(data == 0).sum():,} ({100*(data==0).sum()/len(data):.2f}%)")
        
        return eda_results
    
    def laplace_mechanism(self, value, epsilon, sensitivity):
        """
        Aplica o mecanismo de Laplace para privacidade diferencial
        """
        if sensitivity == 0:
            return value
        
        scale = sensitivity / epsilon
        noise = np.random.laplace(0, scale)
        return value + noise
    
    def apply_differential_privacy(self, column, epsilon, sensitivity=None):
        """
        Aplica privacidade diferencial em uma coluna usando o mecanismo de Laplace
        """
        if column not in self.df_cleaned.columns:
            return None
        
        values = self.df_cleaned[column].dropna()
        
        if len(values) == 0:
            return None
        
        # Calcular sensibilidade se não fornecida
        if sensitivity is None:
            sensitivity = values.max() - values.min()
        
        # Aplicar mecanismo de Laplace
        protected_values = values.apply(lambda x: self.laplace_mechanism(x, epsilon, sensitivity))
        
        return protected_values, sensitivity
    
    def calculate_metrics(self, original, protected):
        """
        Calcula métricas para comparar dados originais e protegidos
        """
        original_clean = original.dropna()
        protected_clean = protected.dropna()
        
        if len(original_clean) == 0 or len(protected_clean) == 0:
            return None
        
        # Alinhar índices
        common_idx = original_clean.index.intersection(protected_clean.index)
        orig_aligned = original_clean.loc[common_idx]
        prot_aligned = protected_clean.loc[common_idx]
        
        # Estatísticas básicas
        mean_orig = np.mean(orig_aligned)
        mean_prot = np.mean(prot_aligned)
        std_orig = np.std(orig_aligned)
        std_prot = np.std(prot_aligned)
        range_orig = orig_aligned.max() - orig_aligned.min()
        
        # Erros
        mae = np.mean(np.abs(orig_aligned - prot_aligned))
        rmse = np.sqrt(np.mean((orig_aligned - prot_aligned)**2))
        mean_rel_error = np.mean(np.abs((orig_aligned - prot_aligned) / (orig_aligned + 1e-10)))
        correlation = np.corrcoef(orig_aligned, prot_aligned)[0, 1]
        
        # Métricas percentuais
        percent_mean_variation = abs((mean_prot - mean_orig) / (mean_orig + 1e-10)) * 100 if mean_orig != 0 else 0
        percent_std_variation = abs((std_prot - std_orig) / (std_orig + 1e-10)) * 100 if std_orig != 0 else 0
        percent_correlation_loss = (1 - correlation) * 100 if not np.isnan(correlation) else 100
        percent_error_vs_range = (mae / (range_orig + 1e-10)) * 100 if range_orig != 0 else 0
        percent_rmse_vs_range = (rmse / (range_orig + 1e-10)) * 100 if range_orig != 0 else 0
        
        metrics = {
            'mean_absolute_error': mae,
            'root_mean_squared_error': rmse,
            'mean_relative_error': mean_rel_error,
            'correlation': correlation,
            'mean_original': mean_orig,
            'mean_protected': mean_prot,
            'std_original': std_orig,
            'std_protected': std_prot,
            'median_original': np.median(orig_aligned),
            'median_protected': np.median(prot_aligned),
            'max_error': np.max(np.abs(orig_aligned - prot_aligned)),
            'min_error': np.min(np.abs(orig_aligned - prot_aligned)),
            'percent_mean_variation': percent_mean_variation,
            'percent_std_variation': percent_std_variation,
            'percent_correlation_loss': percent_correlation_loss,
            'percent_error_vs_range': percent_error_vs_range,
            'percent_rmse_vs_range': percent_rmse_vs_range,
            'range_original': range_orig,
            'skewness_original': stats.skew(orig_aligned),
            'skewness_protected': stats.skew(prot_aligned),
            'kurtosis_original': stats.kurtosis(orig_aligned),
            'kurtosis_protected': stats.kurtosis(prot_aligned)
        }
        
        return metrics
    
    def analyze_epsilon_tradeoff(self, epsilon_values=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0]):
        """
        Analisa o tradeoff entre privacidade (epsilon) e qualidade dos dados
        """
        print("\n" + "="*80)
        print("ANÁLISE DE TRADEOFF ENTRE PRIVACIDADE E QUALIDADE")
        print("="*80)
        
        results = {}
        
        for epsilon in epsilon_values:
            print(f"\nProcessando epsilon = {epsilon}...")
            epsilon_results = {}
            
            for col in self.selected_columns:
                if col not in self.df_cleaned.columns:
                    continue
                    
                print(f"  - Aplicando privacidade diferencial em {col}...")
                
                # Aplicar privacidade diferencial
                protected, sensitivity = self.apply_differential_privacy(col, epsilon)
                
                if protected is not None:
                    # Calcular métricas
                    original = self.df_cleaned[col]
                    metrics = self.calculate_metrics(original, protected)
                    
                    if metrics:
                        epsilon_results[col] = {
                            'metrics': metrics,
                            'sensitivity': sensitivity,
                            'epsilon': epsilon
                        }
            
            results[epsilon] = epsilon_results
        
        return results
    
    def generate_report(self, results, eda_results):
        """
        Gera relatório detalhado em formato acadêmico
        """
        print("\n" + "="*80)
        print("GERANDO RELATÓRIO DETALHADO")
        print("="*80)
        
        report = []
        report.append("="*80)
        report.append("RELATÓRIO DE ANÁLISE DE PRIVACIDADE DIFERENCIAL")
        report.append("EM DADOS DE VEÍCULOS OBD II - ANÁLISE FOCADA EM 2 COLUNAS")
        report.append("="*80)
        report.append("")
        report.append(f"Data de Geração: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Dataset Analisado: {self.csv_path}")
        report.append(f"Total de Registros: {len(self.df_cleaned):,}")
        report.append(f"Total de Colunas: {len(self.df_cleaned.columns)}")
        report.append("")
        
        # Seção 1: Introdução
        report.append("="*80)
        report.append("1. INTRODUÇÃO E METODOLOGIA")
        report.append("="*80)
        report.append("")
        report.append("1.1 Colunas Selecionadas para Análise")
        report.append("-" * 40)
        report.append("Foram selecionadas duas colunas para análise detalhada:")
        report.append("")
        report.append("1. SPEED (Altamente Sensível)")
        report.append("   - Justificativa: Pode revelar padrões de condução, rotas e")
        report.append("     comportamento individual do motorista")
        report.append("   - Risco de privacidade: ALTO")
        report.append("")
        report.append("2. BAROMETRIC_PRESSURE(KPA) (Menos Sensível)")
        report.append("   - Justificativa: Medida física/ambiental que varia pouco e")
        report.append("     não revela diretamente comportamento individual")
        report.append("   - Risco de privacidade: BAIXO-MODERADO")
        report.append("")
        
        # Seção 2: Análise Exploratória
        report.append("="*80)
        report.append("2. ANÁLISE EXPLORATÓRIA DOS DADOS ORIGINAIS")
        report.append("="*80)
        report.append("")
        
        for col in self.selected_columns:
            if col not in eda_results:
                continue
                
            stats = eda_results[col]
            report.append(f"2.{self.selected_columns.index(col) + 1} Análise de {col}")
            report.append("-" * 40)
            report.append("")
            report.append(f"Estatísticas Descritivas:")
            report.append(f"  Média: {stats['mean']:.4f}")
            report.append(f"  Mediana: {stats['median']:.4f}")
            report.append(f"  Desvio Padrão: {stats['std']:.4f}")
            report.append(f"  Min: {stats['min']:.4f}")
            report.append(f"  Max: {stats['max']:.4f}")
            report.append(f"  Range: {stats['range']:.4f}")
            report.append(f"  Q1 (25%): {stats['q25']:.4f}")
            report.append(f"  Q3 (75%): {stats['q75']:.4f}")
            report.append(f"  IQR: {stats['iqr']:.4f}")
            report.append(f"  Coeficiente de Variação: {stats['cv']:.4f}")
            report.append(f"  Assimetria (Skewness): {stats['skewness']:.4f}")
            report.append(f"  Curtose (Kurtosis): {stats['kurtosis']:.4f}")
            report.append("")
            
            # Interpretação
            if stats['skewness'] > 1:
                report.append("  Interpretação: Distribuição positivamente assimétrica (viés à direita)")
            elif stats['skewness'] < -1:
                report.append("  Interpretação: Distribuição negativamente assimétrica (viés à esquerda)")
            else:
                report.append("  Interpretação: Distribuição aproximadamente simétrica")
            
            if abs(stats['kurtosis']) > 3:
                report.append("  Distribuição com caudas pesadas (alta curtose)")
            else:
                report.append("  Distribuição com caudas normais")
            report.append("")
        
        # Seção 3: Resultados por Epsilon
        report.append("="*80)
        report.append("3. RESULTADOS POR NÍVEL DE PRIVACIDADE (ε)")
        report.append("="*80)
        report.append("")
        
        epsilon_values = sorted(results.keys())
        
        for epsilon in epsilon_values:
            report.append(f"3.{epsilon_values.index(epsilon) + 1} Resultados para ε = {epsilon}")
            report.append("-" * 40)
            report.append("")
            
            for col in self.selected_columns:
                if col not in results[epsilon]:
                    continue
                
                data = results[epsilon][col]
                metrics = data['metrics']
                sensitivity = data['sensitivity']
                
                report.append(f"Coluna: {col}")
                report.append(f"  Sensibilidade (Δf): {sensitivity:.2f}")
                report.append("")
                report.append("  Estatísticas Originais vs Protegidas:")
                report.append(f"    Média Original: {metrics['mean_original']:.4f} → Protegida: {metrics['mean_protected']:.4f}")
                report.append(f"    Mediana Original: {metrics['median_original']:.4f} → Protegida: {metrics['median_protected']:.4f}")
                report.append(f"    DP Original: {metrics['std_original']:.4f} → Protegida: {metrics['std_protected']:.4f}")
                report.append("")
                report.append("  Métricas de Qualidade:")
                report.append(f"    MAE: {metrics['mean_absolute_error']:.4f}")
                report.append(f"    RMSE: {metrics['root_mean_squared_error']:.4f}")
                report.append(f"    Correlação: {metrics['correlation']:.4f}")
                report.append("")
                report.append("  Perda de Qualidade (em porcentagem):")
                report.append(f"    Variação na Média: {metrics['percent_mean_variation']:.2f}%")
                report.append(f"    Variação no DP: {metrics['percent_std_variation']:.2f}%")
                report.append(f"    Perda de Correlação: {metrics['percent_correlation_loss']:.2f}%")
                report.append(f"    Erro MAE vs Range: {metrics['percent_error_vs_range']:.2f}%")
                report.append(f"    Erro RMSE vs Range: {metrics['percent_rmse_vs_range']:.2f}%")
                report.append("")
                report.append("  Análise de Distribuição:")
                report.append(f"    Assimetria Original: {metrics['skewness_original']:.4f} → Protegida: {metrics['skewness_protected']:.4f}")
                report.append(f"    Curtose Original: {metrics['kurtosis_original']:.4f} → Protegida: {metrics['kurtosis_protected']:.4f}")
                report.append("")
        
        # Seção 4: Análise Comparativa
        report.append("="*80)
        report.append("4. ANÁLISE COMPARATIVA: ANTES E DEPOIS DA PRIVACIDADE DIFERENCIAL")
        report.append("="*80)
        report.append("")
        
        report.append("4.1 Tabela Comparativa de Métricas")
        report.append("-" * 40)
        report.append("")
        
        for col in self.selected_columns:
            report.append(f"4.1.{self.selected_columns.index(col) + 1} {col}")
            report.append("")
            report.append("ε     | Média Orig | Média Prot | DP Orig | DP Prot | Correlação | Perda Corr (%) | Erro/Range (%)")
            report.append("-" * 100)
            
            for eps in epsilon_values:
                if eps in results and col in results[eps]:
                    m = results[eps][col]['metrics']
                    report.append(f"{eps:5.2f} | {m['mean_original']:10.2f} | {m['mean_protected']:10.2f} | "
                                f"{m['std_original']:7.2f} | {m['std_protected']:7.2f} | "
                                f"{m['correlation']:11.4f} | {m['percent_correlation_loss']:14.2f} | "
                                f"{m['percent_error_vs_range']:13.2f}")
            report.append("")
        
        
        # Salvar relatório
        report_text = "\n".join(report)
        
        with open('differential_privacy_report_2cols.txt', 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print("Relatório salvo em 'differential_privacy_report_2cols.txt'")
        
        return report_text

def main():
    """Função principal"""
    print("="*80)
    print("ANÁLISE DE PRIVACIDADE DIFERENCIAL EM DADOS OBD II")
    print("ANÁLISE FOCADA EM 2 COLUNAS COM ANÁLISE EXPLORATÓRIA COMPLETA")
    print("="*80)
    print()
    
    # Inicializar analisador
    analyzer = DifferentialPrivacyAnalyzer2Cols('archive/exp1_14drivers_14cars_dailyRoutes.csv')
    
    # Carregar dados
    analyzer.load_data()
    
    # Análise exploratória
    eda_results = analyzer.exploratory_data_analysis()
    
    # Análise de tradeoff
    epsilon_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    results = analyzer.analyze_epsilon_tradeoff(epsilon_values)
    
    # Gerar relatório
    report = analyzer.generate_report(results, eda_results)
    
    print("\n" + "="*80)
    print("ANÁLISE CONCLUÍDA COM SUCESSO!")
    print("="*80)
    print("\nArquivo gerado:")
    print("  - differential_privacy_report_2cols.txt (relatório detalhado)")
    print()

if __name__ == "__main__":
    main()
