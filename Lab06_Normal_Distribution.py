import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import norm
import seaborn as sns

class NormalDistribution:
    def __init__(self):
        pass
    
    def generate_sample(self, mean, std, size=200):
        """Generate random sample from normal distribution"""
        return np.random.normal(mean, std, size)
    
    def plot_unimodal_multimodal(self):
        """Show unimodal and multimodal density curves"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Unimodal distributions
        x = np.linspace(-4, 4, 1000)
        
        # Standard normal
        axes[0, 0].plot(x, norm.pdf(x, 0, 1), 'b-', linewidth=2, label='N(0,1)')
        axes[0, 0].fill_between(x, norm.pdf(x, 0, 1), alpha=0.3, color='blue')
        axes[0, 0].set_title('Unimodal: Standard Normal Distribution')
        axes[0, 0].set_xlabel('x')
        axes[0, 0].set_ylabel('Density')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Different means and variances
        axes[0, 1].plot(x, norm.pdf(x, 0, 0.5), 'r-', linewidth=2, label='μ=0, σ=0.5')
        axes[0, 1].plot(x, norm.pdf(x, 0, 1), 'g-', linewidth=2, label='μ=0, σ=1')
        axes[0, 1].plot(x, norm.pdf(x, 0, 2), 'b-', linewidth=2, label='μ=0, σ=2')
        axes[0, 1].plot(x, norm.pdf(x, 2, 1), 'orange', linewidth=2, label='μ=2, σ=1')
        axes[0, 1].set_title('Unimodal: Different Parameters')
        axes[0, 1].set_xlabel('x')
        axes[0, 1].set_ylabel('Density')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Multimodal (mixture of normals)
        x = np.linspace(-6, 6, 1000)
        
        # Bimodal
        bimodal = 0.5 * norm.pdf(x, -2, 0.8) + 0.5 * norm.pdf(x, 2, 0.8)
        axes[1, 0].plot(x, bimodal, 'purple', linewidth=2, label='Bimodal')
        axes[1, 0].fill_between(x, bimodal, alpha=0.3, color='purple')
        axes[1, 0].set_title('Multimodal: Bimodal Distribution')
        axes[1, 0].set_xlabel('x')
        axes[1, 0].set_ylabel('Density')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Trimodal
        trimodal = (0.33 * norm.pdf(x, -3, 0.7) + 
                    0.34 * norm.pdf(x, 0, 0.7) + 
                    0.33 * norm.pdf(x, 3, 0.7))
        axes[1, 1].plot(x, trimodal, 'brown', linewidth=2, label='Trimodal')
        axes[1, 1].fill_between(x, trimodal, alpha=0.3, color='brown')
        axes[1, 1].set_title('Multimodal: Trimodal Distribution')
        axes[1, 1].set_xlabel('x')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def blood_pressure_analysis(self):
        """Analyze diastolic blood pressure distribution"""
        # Generate blood pressure data
        mean_bp = 80
        std_bp = 20
        sample_size = 1000
        
        bp_data = np.random.normal(mean_bp, std_bp, sample_size)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Histogram with normal curve
        axes[0, 0].hist(bp_data, bins=30, density=True, alpha=0.7, 
                       color='skyblue', edgecolor='black')
        x = np.linspace(20, 140, 100)
        axes[0, 0].plot(x, norm.pdf(x, mean_bp, std_bp), 'r-', linewidth=2, 
                       label='Normal Fit')
        axes[0, 0].set_title('Diastolic Blood Pressure Distribution')
        axes[0, 0].set_xlabel('Blood Pressure (mmHg)')
        axes[0, 0].set_ylabel('Density')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Box plot
        axes[0, 1].boxplot(bp_data, vert=False)
        axes[0, 1].set_title('Box Plot of Blood Pressure')
        axes[0, 1].set_xlabel('Blood Pressure (mmHg)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Q-Q plot
        stats.probplot(bp_data, dist="norm", plot=axes[0, 2])
        axes[0, 2].set_title('Q-Q Plot')
        axes[0, 2].grid(True, alpha=0.3)
        
        # Cumulative distribution
        axes[1, 0].hist(bp_data, bins=30, density=True, cumulative=True,
                       alpha=0.7, color='lightgreen', edgecolor='black')
        axes[1, 0].plot(x, norm.cdf(x, mean_bp, std_bp), 'r-', linewidth=2)
        axes[1, 0].set_title('Cumulative Distribution')
        axes[1, 0].set_xlabel('Blood Pressure (mmHg)')
        axes[1, 0].set_ylabel('Cumulative Probability')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Statistics
        stats_text = f"""Sample Statistics:
        Mean: {np.mean(bp_data):.1f}
        Std Dev: {np.std(bp_data):.1f}
        Median: {np.median(bp_data):.1f}
        Skewness: {stats.skew(bp_data):.3f}
        Kurtosis: {stats.kurtosis(bp_data):.3f}
        
        Percentiles:
        25th: {np.percentile(bp_data, 25):.1f}
        50th: {np.percentile(bp_data, 50):.1f}
        75th: {np.percentile(bp_data, 75):.1f}
        
        Normal Range:
        (68%): {mean_bp-std_bp:.0f} - {mean_bp+std_bp:.0f}
        (95%): {mean_bp-2*std_bp:.0f} - {mean_bp+2*std_bp:.0f}"""
        
        axes[1, 1].text(0.1, 0.1, stats_text, transform=axes[1, 1].transAxes,
                       fontsize=10, verticalalignment='bottom',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[1, 1].axis('off')
        
        # Kernel density estimation
        sns.kdeplot(data=bp_data, ax=axes[1, 2], fill=True, color='purple', alpha=0.5)
        axes[1, 2].axvline(mean_bp, color='red', linestyle='--', label='Mean')
        axes[1, 2].axvline(mean_bp - std_bp, color='green', linestyle=':', 
                          label='±1 Std Dev')
        axes[1, 2].axvline(mean_bp + std_bp, color='green', linestyle=':')
        axes[1, 2].set_title('Kernel Density Estimation')
        axes[1, 2].set_xlabel('Blood Pressure (mmHg)')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return bp_data
    
    def sample_analysis(self, mean=100, std=20, size=200):
        """Generate and analyze sample with given parameters"""
        sample = self.generate_sample(mean, std, size)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Histogram
        axes[0, 0].hist(sample, bins=20, density=True, alpha=0.7,
                       color='skyblue', edgecolor='black')
        x = np.linspace(mean - 4*std, mean + 4*std, 100)
        axes[0, 0].plot(x, norm.pdf(x, mean, std), 'r-', linewidth=2)
        axes[0, 0].set_title(f'Sample Distribution (n={size})')
        axes[0, 0].set_xlabel('Value')
        axes[0, 0].set_ylabel('Density')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Time series plot
        axes[0, 1].plot(sample, 'b-', alpha=0.7)
        axes[0, 1].axhline(y=mean, color='r', linestyle='--', label=f'Mean={mean}')
        axes[0, 1].fill_between(range(size), mean-std, mean+std, 
                                alpha=0.2, color='yellow', label='±1 Std Dev')
        axes[0, 1].set_title('Sample Time Series')
        axes[0, 1].set_xlabel('Observation Index')
        axes[0, 1].set_ylabel('Value')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # QQ plot
        stats.probplot(sample, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Statistics table
        stats_text = f"""
        Parameter     Theoretical    Sample
        Mean          {mean:.1f}        {np.mean(sample):.2f}
        Std Dev       {std:.1f}        {np.std(sample):.2f}
        Variance      {std**2:.0f}        {np.var(sample):.2f}
        Min           -              {np.min(sample):.2f}
        Max           -              {np.max(sample):.2f}
        """
        
        axes[1, 1].text(0.1, 0.5, stats_text, transform=axes[1, 1].transAxes,
                       fontsize=12, verticalalignment='center',
                       bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.show()
        
        return sample

# Demonstrate Normal distribution
np.random.seed(42)

print("Normal Distribution Analysis")
print("=" * 40)

# Create Normal distribution object
norm_dist = NormalDistribution()

# 1. Show unimodal and multimodal density curves
print("\n1. Unimodal and Multimodal Density Curves:")
norm_dist.plot_unimodal_multimodal()

# 2. Generate sample with mean=100, std=20, size=200
print("\n2. Random Sample Analysis (mean=100, std=20, n=200):")
sample = norm_dist.sample_analysis(mean=100, std=20, size=200)

# 3. Blood pressure analysis
print("\n3. Diastolic Blood Pressure Analysis:")
bp_data = norm_dist.blood_pressure_analysis()