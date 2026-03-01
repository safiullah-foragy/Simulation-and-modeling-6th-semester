import random
import matplotlib.pyplot as plt
import numpy as np

def fun(x):
    return x ** 3

class NumericalIntegration:
    """
    Monte Carlo numerical integration.
    Estimates the integral of fun(x) over [range_x_in, range_x_out]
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
            random_num_x = random.uniform(self.range_x_in, self.range_x_out)
            random_num_y = random.uniform(self.range_y_in, self.range_y_out)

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
        rectangle_area = (self.range_x_out - self.range_x_in) * (self.range_y_out - self.range_y_in)
        return (self.inside / (self.inside + self.outside)) * rectangle_area
    
    def plot_simulation(self):
        """
        Visualize the Monte Carlo integration with:
        - The function curve
        - The bounding rectangle
        - Random points (red=inside, blue=outside)
        """
        plt.figure(figsize=(10, 8))
        
        # Plot the function curve
        x_curve = np.linspace(self.range_x_in, self.range_x_out, 1000)
        y_curve = [fun(x) for x in x_curve]
        plt.plot(x_curve, y_curve, 'g-', linewidth=2, label='f(x) = x³')
        
        # Plot the bounding rectangle
        rect_x = [self.range_x_in, self.range_x_out, self.range_x_out, self.range_x_in, self.range_x_in]
        rect_y = [self.range_y_in, self.range_y_in, self.range_y_out, self.range_y_out, self.range_y_in]
        plt.plot(rect_x, rect_y, 'k--', linewidth=1.5, label='Bounding Rectangle')
        
        # Plot random points
        plt.scatter(self.inside_points_x, self.inside_points_y, c='red', s=1, alpha=0.5, label=f'Inside ({self.inside} points)')
        plt.scatter(self.outside_points_x, self.outside_points_y, c='blue', s=1, alpha=0.5, label=f'Outside ({self.outside} points)')
        
        plt.xlabel('x', fontsize=12)
        plt.ylabel('y', fontsize=12)
        plt.title('Monte Carlo Numerical Integration\nEstimating ∫x³ dx from 2 to 5', fontsize=14, fontweight='bold')
        plt.legend(loc='upper left', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # Integrate x^3 from 2 to 5  (exact answer: 152.25)
    area_finder = NumericalIntegration(2, 5, 0, 140, iteration=10000)
    result = area_finder.area_approximate()
    print(f"Approximate integral of x^3 from 2 to 5 : {result:.4f}")
    print(f"Exact analytical value                  : 152.25")
    print(f"Error                                   : {abs(result - 152.25):.4f}")
    print(f"\nGenerating visualization...")
    area_finder.plot_simulation()
