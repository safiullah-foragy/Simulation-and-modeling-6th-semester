import random
import matplotlib.pyplot as plt

"""
Bombing Problem - Monte Carlo Simulation

A bomb is dropped over a rectangular target (1000 x 600 ft).
The bomb lands at a random offset scaled by 1.5x the half-dimensions.
We estimate the probability (strike percentage) of hitting the target.
"""

hit_count = 0
miss_count = 0

x_hits, y_hits = [], []
x_misses, y_misses = [], []

SIMULATIONS = 500_000

for _ in range(SIMULATIONS):
    x_random = random.uniform(-1.5, 1.5)
    x_val = 500 * x_random          # scaled to half-width 500
    y_random = random.uniform(-1.5, 1.5)
    y_val = 300 * y_random          # scaled to half-height 300

    if abs(x_val) <= 500 and abs(y_val) <= 300:
        hit_count += 1
        if len(x_hits) < 2000:     # store sample for plot
            x_hits.append(x_val)
            y_hits.append(y_val)
    else:
        miss_count += 1
        if len(x_misses) < 2000:
            x_misses.append(x_val)
            y_misses.append(y_val)

strike_percentage = hit_count / (hit_count + miss_count) * 100
print(f"Simulations       : {SIMULATIONS:,}")
print(f"Hits              : {hit_count:,}")
print(f"Misses            : {miss_count:,}")
print(f"Strike Percentage : {strike_percentage:.4f}%")
print(f"Theoretical (1/1.5^2 = 44.44%) : 44.4444%")

# Visualise
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(x_misses, y_misses, c='red',   s=2, alpha=0.3, label='Miss')
ax.scatter(x_hits,   y_hits,   c='green', s=2, alpha=0.3, label='Hit')
rect = plt.Rectangle((-500, -300), 1000, 600,
                     linewidth=2, edgecolor='blue', facecolor='none', label='Target')
ax.add_patch(rect)
ax.set_xlim(-750, 750)
ax.set_ylim(-450, 450)
ax.set_title(f'Bombing Problem - Monte Carlo\nStrike Percentage: {strike_percentage:.2f}%')
ax.set_xlabel('X (ft)')
ax.set_ylabel('Y (ft)')
ax.legend()
ax.set_aspect('equal')
plt.tight_layout()
plt.show()
