import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.special import factorial

class PoissonDistribution:
    def __init__(self, lambda_param, max_calls=15):
        """
        Poisson distribution simulation for call center
        
        Parameters:
        lambda_param: average number of calls per hour
        max_calls: maximum number of calls to consider
        """
        self.lambda_param = lambda_param
        self.max_calls = max_calls
        
    def poisson_pmf(self, k):
        """Calculate Poisson PMF"""
        return (np.exp(-self.lambda_param) * (self.lambda_param ** k)) / factorial(k)
    
    def calculate_probabilities(self):
        """Calculate probabilities for 0 to max_calls"""
        k_values = np.arange(0, self.max_calls + 1)
        probabilities = [self.poisson_pmf(k) for k in k_values]
        
        return k_values, probabilities
    
    def simulate_samples(self, sample_size=10000):
        """Generate Poisson random variates"""
        samples = np.random.poisson(self.lambda_param, sample_size)
        return samples
    
    def plot_pmf_comparison(self):
        """Plot PMF for different lambda values"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        lambdas = [5, 10, 15, 20]
        
        for idx, lam in enumerate(lambdas):
            ax = axes[idx // 2, idx % 2]
            
            # Theoretical PMF
            k = np.arange(0, 25)
            pmf = (np.exp(-lam) * (lam ** k)) / factorial(k)
            
            ax.bar(k, pmf, alpha=0.7, color='skyblue', edgecolor='black')
            ax.set_title(f'Poisson Distribution (λ={lam} calls/hour)')
            ax.set_xlabel('Number of Calls (k)')
            ax.set_ylabel('Probability P(X = k)')
            ax.grid(True, alpha=0.3)
            
            # Highlight specific values
            if lam == 5:
                ax.axvline(x=5, color='red', linestyle='--', label='λ=5')
            elif lam == 10:
                ax.axvline(x=10, color='red', linestyle='--', label='λ=10')
            
        plt.tight_layout()
        plt.show()
    
    def detailed_analysis(self, lambda_values=[5, 10, 15]):
        """Detailed analysis for specified lambda values"""
        fig, axes = plt.subplots(len(lambda_values), 2, figsize=(15, 5*len(lambda_values)))
        
        for idx, lam in enumerate(lambda_values):
            # Calculate probabilities
            old_lambda = self.lambda_param
            self.lambda_param = lam
            k_values, probabilities = self.calculate_probabilities()
            self.lambda_param = old_lambda
            
            # Generate samples
            samples = np.random.poisson(lam, 10000)
            
            # PMF plot
            ax1 = axes[idx, 0] if len(lambda_values) > 1 else axes[0]
            ax1.bar(k_values, probabilities, alpha=0.7, color='skyblue', 
                   edgecolor='black', label=f'λ={lam}')
            ax1.set_title(f'Probability Mass Function (λ={lam})')
            ax1.set_xlabel('Number of Calls (k)')
            ax1.set_ylabel('Probability P(X = k)')
            ax1.grid(True, alpha=0.3)
            
            # Add text with probabilities
            for i, (k, prob) in enumerate(zip(k_values[:11], probabilities[:11])):
                ax1.text(k, prob + 0.005, f'{prob:.3f}', ha='center', va='bottom', 
                        fontsize=8, rotation=45)
            
            # Histogram of simulated data
            ax2 = axes[idx, 1] if len(lambda_values) > 1 else axes[1]
            ax2.hist(samples, bins=range(lam*3), density=True, alpha=0.7, 
                    color='lightgreen', edgecolor='black')
            ax2.plot(k_values, probabilities, 'ro-', linewidth=2, markersize=4, 
                    label='Theoretical')
            ax2.set_title(f'Simulated Distribution (λ={lam}, n=10000)')
            ax2.set_xlabel('Number of Calls')
            ax2.set_ylabel('Relative Frequency')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # Print probabilities for 0-10 calls
            print(f"\nProbabilities for lambda = {lam} calls/hour:")
            print("-" * 40)
            for k in range(11):
                print(f"P(X = {k:2d}) = {probabilities[k]:.4f}")

# Demonstrate Poisson distribution
np.random.seed(42)

print("Poisson Distribution - Call Center Simulation")
print("=" * 50)

# Create Poisson distribution object
poisson = PoissonDistribution(lambda_param=5, max_calls=15)

# Detailed analysis for specified lambda values
poisson.detailed_analysis([5, 10, 15])

# Comparison plot for different lambda values
poisson.plot_pmf_comparison()

# Additional visualization: Effect of lambda on distribution
fig, ax = plt.subplots(figsize=(12, 6))

lambdas = [2, 5, 8, 12, 15]
colors = ['blue', 'green', 'red', 'purple', 'orange']

for lam, color in zip(lambdas, colors):
    k = np.arange(0, 25)
    pmf = (np.exp(-lam) * (lam ** k)) / factorial(k)
    ax.plot(k, pmf, 'o-', linewidth=2, markersize=6, color=color, 
            label=f'λ={lam}', alpha=0.7)

ax.set_title('Poisson Distribution for Different λ Values')
ax.set_xlabel('Number of Calls (k)')
ax.set_ylabel('Probability P(X = k)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()