import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.special import lambertw
import warnings
warnings.filterwarnings('ignore')

class InverseTransformSampling:
    def __init__(self, n_samples=10000):
        """
        Initialize inverse transform sampling
        
        Parameters:
        n_samples: number of random variates to generate
        """
        self.n_samples = n_samples
        self.uniform_samples = None
        self.generated_samples = None
        
    def generate_uniform(self):
        """Generate uniform random numbers"""
        self.uniform_samples = np.random.uniform(0, 1, self.n_samples)
        return self.uniform_samples
    
    # 1. Exponential Distribution
    def exponential_cdf_inverse(self, u, rate=1.0):
        """Inverse CDF for exponential distribution: F^(-1)(u) = -ln(1-u)/λ"""
        return -np.log(1 - u) / rate
    
    def sample_exponential(self, rate=1.0):
        """Generate exponential random variates"""
        if self.uniform_samples is None:
            self.generate_uniform()
        return self.exponential_cdf_inverse(self.uniform_samples, rate)
    
    # 2. Uniform Distribution
    def uniform_cdf_inverse(self, u, a=0, b=1):
        """Inverse CDF for uniform distribution: F^(-1)(u) = a + u(b-a)"""
        return a + u * (b - a)
    
    def sample_uniform(self, a=0, b=1):
        """Generate uniform random variates"""
        if self.uniform_samples is None:
            self.generate_uniform()
        return self.uniform_cdf_inverse(self.uniform_samples, a, b)
    
    # 3. Triangular Distribution
    def triangular_cdf_inverse(self, u, a=0, b=1, c=0.5):
        """Inverse CDF for triangular distribution"""
        if c == (a + b) / 2:  # Symmetric case
            return a + (b - a) * np.where(u <= 0.5, np.sqrt(u), 1 - np.sqrt(1 - u))
        else:
            # General case
            fc = (c - a) / (b - a)
            mask = u <= fc
            result = np.zeros_like(u)
            result[mask] = a + np.sqrt(u[mask] * (b - a) * (c - a))
            result[~mask] = b - np.sqrt((1 - u[~mask]) * (b - a) * (b - c))
            return result
    
    def sample_triangular(self, a=0, b=1, c=0.5):
        """Generate triangular random variates"""
        if self.uniform_samples is None:
            self.generate_uniform()
        return self.triangular_cdf_inverse(self.uniform_samples, a, b, c)
    
    # 4. Pareto Distribution
    def pareto_cdf_inverse(self, u, xm=1, alpha=1):
        """Inverse CDF for Pareto distribution: F^(-1)(u) = xm / (1-u)^(1/alpha)"""
        return xm / (1 - u) ** (1/alpha)
    
    def sample_pareto(self, xm=1, alpha=1):
        """Generate Pareto random variates"""
        if self.uniform_samples is None:
            self.generate_uniform()
        return self.pareto_cdf_inverse(self.uniform_samples, xm, alpha)
    
    # 5. Weibull Distribution
    def weibull_cdf_inverse(self, u, lam=1, k=1):
        """Inverse CDF for Weibull distribution: F^(-1)(u) = lam * (-ln(1-u))^(1/k)"""
        return lam * (-np.log(1 - u)) ** (1/k)
    
    def sample_weibull(self, lam=1, k=1):
        """Generate Weibull random variates"""
        if self.uniform_samples is None:
            self.generate_uniform()
        return self.weibull_cdf_inverse(self.uniform_samples, lam, k)
    
    # 6. Logistic Distribution
    def logistic_cdf_inverse(self, u, mu=0, s=1):
        """Inverse CDF for logistic distribution: F^(-1)(u) = mu + s * ln(u/(1-u))"""
        return mu + s * np.log(u / (1 - u))
    
    def sample_logistic(self, mu=0, s=1):
        """Generate logistic random variates"""
        if self.uniform_samples is None:
            self.generate_uniform()
        return self.logistic_cdf_inverse(self.uniform_samples, mu, s)
    
    # 7. Cauchy Distribution
    def cauchy_cdf_inverse(self, u, x0=0, gamma=1):
        """Inverse CDF for Cauchy distribution: F^(-1)(u) = x0 + gamma * tan(π(u-0.5))"""
        return x0 + gamma * np.tan(np.pi * (u - 0.5))
    
    def sample_cauchy(self, x0=0, gamma=1):
        """Generate Cauchy random variates"""
        if self.uniform_samples is None:
            self.generate_uniform()
        return self.cauchy_cdf_inverse(self.uniform_samples, x0, gamma)
    
    def plot_distribution(self, samples, distribution_name, params, theoretical_pdf=None):
        """Plot generated samples and compare with theoretical distribution"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 1. Histogram of samples
        axes[0, 0].hist(samples, bins=50, density=True, alpha=0.7,
                        color='skyblue', edgecolor='black')
        if theoretical_pdf:
            x = np.linspace(np.percentile(samples, 1), np.percentile(samples, 99), 200)
            axes[0, 0].plot(x, theoretical_pdf(x), 'r-', linewidth=2, 
                           label='Theoretical')
        axes[0, 0].set_title(f'{distribution_name} Distribution')
        axes[0, 0].set_xlabel('Value')
        axes[0, 0].set_ylabel('Density')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Uniform samples vs transformed samples
        axes[0, 1].scatter(self.uniform_samples[:500], samples[:500], 
                          alpha=0.5, s=10, c='blue')
        axes[0, 1].set_title('Uniform vs Transformed Samples')
        axes[0, 1].set_xlabel('Uniform U')
        axes[0, 1].set_ylabel('Transformed X')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Q-Q plot
        axes[0, 2].scatter(np.sort(samples), 
                          np.sort(np.random.normal(0, 1, len(samples))), 
                          alpha=0.5, s=10)
        axes[0, 2].plot([-4, 4], [-4, 4], 'r--')
        axes[0, 2].set_title('Q-Q Plot (vs Normal)')
        axes[0, 2].set_xlabel('Sample Quantiles')
        axes[0, 2].set_ylabel('Normal Quantiles')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Time series plot
        axes[1, 0].plot(samples[:200], 'b-', alpha=0.7, linewidth=0.5)
        axes[1, 0].set_title('First 200 Samples')
        axes[1, 0].set_xlabel('Index')
        axes[1, 0].set_ylabel('Value')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Cumulative distribution
        axes[1, 1].hist(samples, bins=50, density=True, cumulative=True,
                        alpha=0.7, color='lightgreen', edgecolor='black')
        if theoretical_pdf:
            x = np.linspace(np.percentile(samples, 1), np.percentile(samples, 99), 200)
            try:
                from scipy.integrate import cumulative_trapezoid as cumtrapz
            except ImportError:
                from scipy.integrate import cumtrapz
            y = theoretical_pdf(x)
            axes[1, 1].plot(x, np.cumsum(y)/np.sum(y), 'r-', linewidth=2)
        axes[1, 1].set_title('Cumulative Distribution')
        axes[1, 1].set_xlabel('Value')
        axes[1, 1].set_ylabel('Cumulative Probability')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Statistics table
        stats_text = f"""Distribution: {distribution_name}
        Parameters: {params}
        
        Sample Statistics:
        Mean: {np.mean(samples):.4f}
        Std Dev: {np.std(samples):.4f}
        Skewness: {stats.skew(samples):.4f}
        Kurtosis: {stats.kurtosis(samples):.4f}
        Min: {np.min(samples):.4f}
        Max: {np.max(samples):.4f}
        
        KS Test p-value: {stats.kstest(samples, 'norm')[1]:.4f}"""
        
        axes[1, 2].text(0.1, 0.5, stats_text, transform=axes[1, 2].transAxes,
                        fontsize=10, verticalalignment='center',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def demonstrate_all(self):
        """Demonstrate inverse transform sampling for all distributions"""
        print("Inverse Transform Sampling Demonstration")
        print("=" * 50)
        
        # Generate uniform samples
        self.generate_uniform()
        
        # 1. Exponential Distribution
        print("\n1. Exponential Distribution (lambda=2.0)")
        exp_samples = self.sample_exponential(rate=2.0)
        self.plot_distribution(
            exp_samples, 
            "Exponential", 
            {"rate": 2.0},
            lambda x: 2.0 * np.exp(-2.0 * x) * (x >= 0)
        )
        
        # 2. Uniform Distribution
        print("\n2. Uniform Distribution [0, 10]")
        uniform_samples = self.sample_uniform(a=0, b=10)
        self.plot_distribution(
            uniform_samples,
            "Uniform",
            {"a": 0, "b": 10},
            lambda x: (x >= 0) * (x <= 10) * 0.1
        )
        
        # 3. Triangular Distribution
        print("\n3. Triangular Distribution (a=0, b=10, c=5)")
        triangular_samples = self.sample_triangular(a=0, b=10, c=5)
        self.plot_distribution(
            triangular_samples,
            "Triangular",
            {"a": 0, "b": 10, "c": 5},
            None
        )
        
        # 4. Pareto Distribution
        print("\n4. Pareto Distribution (xm=1, alpha=2)")
        pareto_samples = self.sample_pareto(xm=1, alpha=2)
        self.plot_distribution(
            pareto_samples,
            "Pareto",
            {"xm": 1, "alpha": 2},
            lambda x: 2 / x**3 * (x >= 1)
        )
        
        # 5. Weibull Distribution
        print("\n5. Weibull Distribution (lambda=1, k=2)")
        weibull_samples = self.sample_weibull(lam=1, k=2)
        self.plot_distribution(
            weibull_samples,
            "Weibull",
            {"λ": 1, "k": 2},
            lambda x: 2 * x * np.exp(-x**2) * (x >= 0)
        )
        
        # 6. Logistic Distribution
        print("\n6. Logistic Distribution (mu=0, s=1)")
        logistic_samples = self.sample_logistic(mu=0, s=1)
        self.plot_distribution(
            logistic_samples,
            "Logistic",
            {"μ": 0, "s": 1},
            lambda x: np.exp(-x) / (1 + np.exp(-x))**2
        )
        
        # 7. Cauchy Distribution
        print("\n7. Cauchy Distribution (x0=0, gamma=1)")
        cauchy_samples = self.sample_cauchy(x0=0, gamma=1)
        # Truncate extreme values for better visualization
        cauchy_samples = cauchy_samples[np.abs(cauchy_samples) < 10]
        self.plot_distribution(
            cauchy_samples,
            "Cauchy",
            {"x0": 0, "γ": 1},
            lambda x: 1 / (np.pi * (1 + x**2))
        )

# Demonstrate inverse transform sampling
np.random.seed(42)

print("Inverse Transform Sampling Method")
print("=" * 50)

# Create sampler
sampler = InverseTransformSampling(n_samples=10000)

# Demonstrate all distributions
sampler.demonstrate_all()

# Additional demonstration: Comparison with built-in functions
print("\n\nComparison with Built-in Random Functions")
print("=" * 50)

# Generate samples using both methods
n_samples = 10000

# Exponential distribution
rate = 2.0
inverse_exp = sampler.sample_exponential(rate)
builtin_exp = np.random.exponential(scale=1/rate, size=n_samples)

# Plot comparison
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Exponential comparison
axes[0, 0].hist(inverse_exp, bins=50, density=True, alpha=0.5, 
                label='Inverse Transform', color='blue')
axes[0, 0].hist(builtin_exp, bins=50, density=True, alpha=0.5,
                label='Built-in', color='red')
axes[0, 0].set_title('Exponential Distribution (λ=2)')
axes[0, 0].set_xlabel('Value')
axes[0, 0].set_ylabel('Density')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Q-Q plot for exponential
axes[0, 1].scatter(np.sort(inverse_exp), np.sort(builtin_exp), alpha=0.5, s=10)
axes[0, 1].plot([0, 3], [0, 3], 'r--')
axes[0, 1].set_title('Q-Q Plot: Inverse vs Built-in')
axes[0, 1].set_xlabel('Inverse Transform Quantiles')
axes[0, 1].set_ylabel('Built-in Quantiles')
axes[0, 1].grid(True, alpha=0.3)

# Difference plot
axes[0, 2].hist(inverse_exp - builtin_exp, bins=50, alpha=0.7,
                color='green', edgecolor='black')
axes[0, 2].set_title('Difference (Inverse - Built-in)')
axes[0, 2].set_xlabel('Difference')
axes[0, 2].set_ylabel('Frequency')
axes[0, 2].grid(True, alpha=0.3)

# Uniform distribution comparison
inverse_unif = sampler.sample_uniform(0, 1)
builtin_unif = np.random.uniform(0, 1, n_samples)

axes[1, 0].hist(inverse_unif, bins=50, density=True, alpha=0.5,
                label='Inverse Transform', color='blue')
axes[1, 0].hist(builtin_unif, bins=50, density=True, alpha=0.5,
                label='Built-in', color='red')
axes[1, 0].set_title('Uniform Distribution [0,1]')
axes[1, 0].set_xlabel('Value')
axes[1, 0].set_ylabel('Density')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# KS test p-values
ks_exp = stats.ks_2samp(inverse_exp, builtin_exp)
ks_unif = stats.ks_2samp(inverse_unif, builtin_unif)

stats_text = f"""Kolmogorov-Smirnov Test:
        
Exponential:
Statistic: {ks_exp.statistic:.4f}
p-value: {ks_exp.pvalue:.4f}

Uniform:
Statistic: {ks_unif.statistic:.4f}
p-value: {ks_unif.pvalue:.4f}

Conclusion: {'Good fit' if ks_exp.pvalue > 0.05 else 'Poor fit'}"""

axes[1, 1].text(0.1, 0.5, stats_text, transform=axes[1, 1].transAxes,
                fontsize=12, verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
axes[1, 1].axis('off')

# Scatter plot of uniform vs transformed
axes[1, 2].scatter(inverse_unif[:500], inverse_exp[:500], 
                   alpha=0.5, s=10, c='purple')
axes[1, 2].set_title('Uniform vs Exponential Samples')
axes[1, 2].set_xlabel('Uniform U')
axes[1, 2].set_ylabel('Exponential X')
axes[1, 2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()