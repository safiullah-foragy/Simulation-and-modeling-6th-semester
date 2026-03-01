import random
import math
import matplotlib.pyplot as plt
import numpy as np

def fun(x):
    return math.sqrt(1 - x * x)

class PiEstimation:
    """
    Estimate Pi via Monte Carlo by computing the area under
    the quarter-circle curve y = sqrt(1-x^2) and multiplying by 4.
    """
    def __init__(self, range_x_in, range_x_out, range_y_in, range_y_out, iteration=50):
        self.inside = 0
        self.outside = 0
        self.iteration = iteration
        self.range_x_in = range_x_in
        self.range_x_out = range_x_out
        self.range_y_in = range_y_in
        self.range_y_out = range_y_out
        self.inside_points_x = []
        self.inside_points_y = []
        self.outside_points_x = []
        self.outside_points_y = []

    def run(self):
        iteration = self.iteration
        while iteration > 0:
            random_num_x = random.random()
            random_num_y = random.random()

            y_real_value = fun(random_num_x)
            if random_num_y <= y_real_value:
                self.inside += 1
                self.inside_points_x.append(random_num_x)
                self.inside_points_y.append(random_num_y)
            else:
                self.outside += 1
                self.outside_points_x.append(random_num_x)
                self.outside_points_y.append(random_num_y)

            iteration -= 1

    def area_approximate(self):
        self.run()
        return (self.inside / (self.inside + self.outside)) * 4
    
    def plot_simulation(self):
        """
        Visualize the Monte Carlo Pi estimation with:
        - The quarter-circle curve
        - The unit square
        - Random points (red=inside circle, blue=outside circle)
        """
        plt.figure(figsize=(10, 10))
        
        # Plot the quarter-circle curve
        x_curve = np.linspace(0, 1, 1000)
        y_curve = [fun(x) for x in x_curve]
        plt.plot(x_curve, y_curve, 'g-', linewidth=2, label='Quarter Circle: y = √(1-x²)')
        
        # Plot the unit square
        square_x = [0, 1, 1, 0, 0]
        square_y = [0, 0, 1, 1, 0]
        plt.plot(square_x, square_y, 'k--', linewidth=1.5, label='Unit Square')
        
        # Plot random points
        plt.scatter(self.inside_points_x, self.inside_points_y, c='red', s=1, alpha=0.5, label=f'Inside Circle ({self.inside} points)')
        plt.scatter(self.outside_points_x, self.outside_points_y, c='blue', s=1, alpha=0.5, label=f'Outside Circle ({self.outside} points)')
        
        plt.xlabel('x', fontsize=12)
        plt.ylabel('y', fontsize=12)
        plt.title('Monte Carlo Pi Estimation\nπ ≈ 4 × (Points Inside / Total Points)', fontsize=14, fontweight='bold')
        plt.legend(loc='upper right', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        plt.xlim(-0.05, 1.05)
        plt.ylim(-0.05, 1.05)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    estimator = PiEstimation(0, 1, 0, 1, iteration=10000)
    estimated_pi = estimator.area_approximate()
    print(f"Estimated Pi : {estimated_pi:.5f}")
    print(f"Actual Pi    : {math.pi:.5f}")
    print(f"Error        : {abs(estimated_pi - math.pi):.6f}")
    print(f"\nGenerating visualization...")
    estimator.plot_simulation()
