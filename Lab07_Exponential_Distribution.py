import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import expon

class ExponentialDistribution:
    def __init__(self):
        pass
    
    def calculate_probability(self, rate_param, time_threshold):
        """
        Calculate P(X > time_threshold) for exponential distribution
        
        Parameters:
        rate_param: rate parameter (λ)
        time_threshold: time threshold (t)
        """
        # For exponential: P(X > t) = e^(-λt)
        probability = np.exp(-rate_param * time_threshold)
        return probability
    
    def covid_wave_analysis(self):
        """Analyze COVID-19 wave occurrence"""
        # Average time between waves = 100 days
        # So rate parameter λ = 1/100 = 0.01 per day
        rate = 1/100
        time_threshold = 120
        
        # Calculate probability
        prob = self.calculate_probability(rate, time_threshold)
        
        print("COVID-19 Wave Analysis")
        print("=" * 40)
        print(f"Average time between waves: 100 days")
        print(f"Rate parameter (lambda): {rate:.4f} per day")
        print(f"Probability of waiting > 120 days: {prob:.4f}")
        print(f"P(X > 120) = e^(-{rate:.4f} * 120) = {prob:.4f}")
        
        # Visualize
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # PDF
        x = np.linspace(0, 500, 1000)
        pdf = rate * np.exp(-rate * x)
        
        axes[0, 0].plot(x, pdf, 'b-', linewidth=2)
        axes[0, 0].fill_between(x[x > time_threshold], 
                                pdf[x > time_threshold], 
                                alpha=0.5, color='red', 
                                label=f'P(X > {time_threshold}) = {prob:.3f}')
        axes[0, 0].axvline(x=time_threshold, color='red', linestyle='--')
        axes[0, 0].set_title('Exponential PDF - COVID Wave Intervals')
        axes[0, 0].set_xlabel('Days until next wave')
        axes[0, 0].set_ylabel('Probability Density')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # CDF
        cdf = 1 - np.exp(-rate * x)
        axes[0, 1].plot(x, cdf, 'g-', linewidth=2)
        axes[0, 1].axhline(y=1-prob, color='red', linestyle='--', 
                           label=f'F({time_threshold}) = {1-prob:.3f}')
        axes[0, 1].axvline(x=time_threshold, color='red', linestyle='--')
        axes[0, 1].set_title('Exponential CDF')
        axes[0, 1].set_xlabel('Days until next wave')
        axes[0, 1].set_ylabel('Cumulative Probability')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Generate and plot samples
        samples = np.random.exponential(scale=1/rate, size=1000)
        
        axes[1, 0].hist(samples, bins=50, density=True, alpha=0.7,
                       color='skyblue', edgecolor='black')
        axes[1, 0].plot(x, pdf, 'r-', linewidth=2, label='Theoretical PDF')
        axes[1, 0].set_title('Simulated Wave Intervals (1000 samples)')
        axes[1, 0].set_xlabel('Days until next wave')
        axes[1, 0].set_ylabel('Density')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Box plot
        axes[1, 1].boxplot(samples, vert=False)
        axes[1, 1].set_title('Box Plot of Wave Intervals')
        axes[1, 1].set_xlabel('Days')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return prob
    
    def simulate_rate_parameters(self, rates=[0.5, 1.0, 2.0, 4.0]):
        """Simulate exponential distributions with different rate parameters"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        for idx, rate in enumerate(rates):
            ax = axes[idx // 2, idx % 2]
            
            # Generate samples
            scale = 1/rate
            samples = np.random.exponential(scale=scale, size=1000)
            
            # Plot histogram
            ax.hist(samples, bins=50, density=True, alpha=0.7,
                   color='skyblue', edgecolor='black')
            
            # Plot theoretical PDF
            x = np.linspace(0, np.max(samples), 200)
            pdf = rate * np.exp(-rate * x)
            ax.plot(x, pdf, 'r-', linewidth=2, label='Theoretical')
            
            ax.set_title(f'Exponential Distribution (λ={rate})')
            ax.set_xlabel('x')
            ax.set_ylabel('Density')
            
            # Add statistics
            mean = np.mean(samples)
            std = np.std(samples)
            theoretical_mean = 1/rate
            
            stats_text = f'Mean: {mean:.2f}\nTheo Mean: {theoretical_mean:.2f}\nStd: {std:.2f}'
            ax.text(0.7, 0.7, stats_text, transform=ax.transAxes,
                   fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def memoryless_property_demo(self):
        """Demonstrate the memoryless property of exponential distribution"""
        rate = 0.5
        
        # Memoryless property: P(X > s + t | X > s) = P(X > t)
        s = 2
        t_values = np.linspace(0, 5, 100)
        
        # Calculate probabilities
        p_original = np.exp(-rate * t_values)
        p_conditional = np.exp(-rate * t_values)  # Should be equal
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot memoryless property
        axes[0].plot(t_values, p_original, 'b-', linewidth=2, label='P(X > t)')
        axes[0].plot(t_values, p_conditional, 'r--', linewidth=2, 
                    label='P(X > s+t | X > s)')
        axes[0].set_title('Memoryless Property of Exponential Distribution')
        axes[0].set_xlabel('t')
        axes[0].set_ylabel('Probability')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Generate samples and show empirical memoryless property
        samples = np.random.exponential(scale=1/rate, size=10000)
        samples_given_s = samples[samples > s] - s
        
        axes[1].hist(samples, bins=50, density=True, alpha=0.5, 
                    label='Original', color='blue')
        axes[1].hist(samples_given_s, bins=50, density=True, alpha=0.5,
                    label='Conditional (X > s)', color='red')
        axes[1].set_title('Empirical Demonstration')
        axes[1].set_xlabel('x')
        axes[1].set_ylabel('Density')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# Demonstrate Exponential distribution
np.random.seed(42)

print("Exponential Distribution Analysis")
print("=" * 40)

# Create Exponential distribution object
exp_dist = ExponentialDistribution()

# 1. COVID-19 wave analysis
print("\n1. COVID-19 Wave Analysis:")
covid_prob = exp_dist.covid_wave_analysis()

# 2. Simulate different rate parameters
print("\n2. Simulation with different rate parameters:")
exp_dist.simulate_rate_parameters(rates=[0.5, 1.0, 2.0, 4.0])

# 3. Demonstrate memoryless property
print("\n3. Memoryless Property Demonstration:")
exp_dist.memoryless_property_demo()