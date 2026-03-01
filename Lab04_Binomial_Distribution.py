import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.special import comb

class BinomialDistribution:
    def __init__(self, n, p, size=1000):
        """
        Binomial distribution simulation
        
        Parameters:
        n: number of trials
        p: probability of success per trial
        size: number of experiments
        """
        self.n = n
        self.p = p
        self.size = size
        self.samples = None
        
    def generate_samples(self):
        """Generate Binomial random variates"""
        # Method 1: Sum of Bernoulli trials
        self.samples = np.zeros(self.size)
        
        for i in range(self.size):
            # Perform n Bernoulli trials
            trials = np.random.uniform(0, 1, self.n) < self.p
            self.samples[i] = np.sum(trials)
            
        return self.samples
    
    def theoretical_pmf(self, k):
        """Calculate theoretical PMF value"""
        return comb(self.n, k) * (self.p ** k) * ((1 - self.p) ** (self.n - k))
    
    def calculate_statistics(self):
        """Calculate sample statistics"""
        if self.samples is None:
            self.generate_samples()
            
        sample_mean = np.mean(self.samples)
        sample_var = np.var(self.samples)
        
        # Theoretical values
        theo_mean = self.n * self.p
        theo_var = self.n * self.p * (1 - self.p)
        
        return {
            'Sample Mean': sample_mean,
            'Theoretical Mean': theo_mean,
            'Sample Variance': sample_var,
            'Theoretical Variance': theo_var,
            'Minimum': np.min(self.samples),
            'Maximum': np.max(self.samples)
        }
    
    def plot_distribution(self):
        """Plot Binomial distribution"""
        if self.samples is None:
            self.generate_samples()
            
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Empirical histogram
        axes[0, 0].hist(self.samples, bins=range(self.n+2), density=True, 
                       alpha=0.7, color='skyblue', edgecolor='black', align='left')
        
        # Overlay theoretical PMF
        k_values = np.arange(0, self.n+1)
        theo_probs = [self.theoretical_pmf(k) for k in k_values]
        axes[0, 0].plot(k_values, theo_probs, 'ro-', linewidth=2, markersize=8, 
                       label='Theoretical')
        axes[0, 0].set_title(f'Binomial Distribution (n={self.n}, p={self.p})')
        axes[0, 0].set_xlabel('Number of Successes (k)')
        axes[0, 0].set_ylabel('Probability')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Cumulative distribution
        axes[0, 1].hist(self.samples, bins=range(self.n+2), density=True, 
                       cumulative=True, alpha=0.7, color='lightgreen', 
                       edgecolor='black', align='left')
        axes[0, 1].plot(k_values, np.cumsum(theo_probs), 'ro-', linewidth=2, 
                       label='Theoretical CDF')
        axes[0, 1].set_title('Cumulative Distribution Function')
        axes[0, 1].set_xlabel('Number of Successes (k)')
        axes[0, 1].set_ylabel('Cumulative Probability')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Q-Q plot
        axes[1, 0].scatter(k_values, [self.theoretical_pmf(k) * self.size for k in k_values], 
                          alpha=0.7, color='purple')
        axes[1, 0].plot([0, max(k_values)], [0, max(k_values)], 'r--', linewidth=2)
        axes[1, 0].set_title('Empirical vs Theoretical Frequencies')
        axes[1, 0].set_xlabel('Theoretical Frequency')
        axes[1, 0].set_ylabel('Empirical Frequency')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Different n values comparison
        n_values = [5, 10, 20, 30]
        for n in n_values:
            samples = np.random.binomial(n, self.p, self.size)
            axes[1, 1].hist(samples, bins=range(n+2), alpha=0.5, density=True, 
                           label=f'n={n}', edgecolor='black')
        
        axes[1, 1].set_title(f'Binomial Distributions for Different n (p={self.p})')
        axes[1, 1].set_xlabel('Number of Successes')
        axes[1, 1].set_ylabel('Probability Density')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# Demonstrate Binomial distribution
np.random.seed(42)

print("Binomial Distribution Simulation")
print("=" * 40)

# Test with different parameters
configs = [(10, 0.3), (20, 0.5), (15, 0.7)]

for n, p in configs:
    print(f"\nBinomial Distribution: n={n}, p={p}")
    binom = BinomialDistribution(n, p, size=10000)
    stats_dict = binom.calculate_statistics()
    
    for key, value in stats_dict.items():
        print(f"{key}: {value:.4f}")
    
    binom.plot_distribution()