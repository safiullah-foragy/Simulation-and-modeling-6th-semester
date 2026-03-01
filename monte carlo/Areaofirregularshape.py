import random
import matplotlib.pyplot as plt

def point_in_polygon(x, y, polygon):
    """
    Ray casting algorithm to determine if a point is inside a polygon.
    Returns True if point (x, y) is inside the polygon.
    """
    n = len(polygon)
    inside = False
    
    p1x, p1y = polygon[0]
    for i in range(1, n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    
    return inside

def calculate_polygon_area(coords):
    """
    Calculate the area of a polygon using the Shoelace formula.
    """
    n = len(coords)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += coords[i][0] * coords[j][1]
        area -= coords[j][0] * coords[i][1]
    area = abs(area) / 2.0
    return area

# Define the irregular shape
coords = [(1, 1), (10, 95), (40, 70), (50, 50), (30, 20)]

x = [coord[0] for coord in coords]
y = [coord[1] for coord in coords]

x_inside = []
y_inside = []
x_outside = []
y_outside = []

inside = 0
outside = 0

# Monte Carlo simulation
iterations = 10000
for _ in range(iterations):
    x_rand = random.uniform(0, 60)
    y_rand = random.uniform(0, 100)
    
    if point_in_polygon(x_rand, y_rand, coords):
        inside += 1
        x_inside.append(x_rand)
        y_inside.append(y_rand)
    else:
        outside += 1
        x_outside.append(x_rand)
        y_outside.append(y_rand)

# Plotting
plt.figure(figsize=(10, 8))

# Plot outside points (blue)
plt.scatter(x_outside, y_outside, c='blue', s=1, alpha=0.3, label=f'Outside ({outside} points)')

# Plot inside points (red)
plt.scatter(x_inside, y_inside, c='red', s=1, alpha=0.5, label=f'Inside ({inside} points)')

# Plot the polygon boundary
plt.plot(x + [x[0]], y + [y[0]], color='green', linewidth=2, label='Irregular Shape')

# Plot bounding rectangle
plt.plot([0, 60, 60, 0, 0], [0, 0, 100, 100, 0], 'k--', linewidth=1, label='Bounding Box')

plt.title(f'Monte Carlo: Area of Irregular Shape\nInside: {inside}, Outside: {outside}', 
          fontsize=14, fontweight='bold')
plt.xlabel('X-axis', fontsize=12)
plt.ylabel('Y-axis', fontsize=12)
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)

# Calculate areas
actual_area = calculate_polygon_area(coords)
predicted_area = (inside / (inside + outside)) * (60 * 100)

print(f"Predicted Area : {predicted_area:.2f}")
print(f"Actual Area    : {actual_area:.2f}")
print(f"Error          : {abs(predicted_area - actual_area):.2f}")
print(f"Error %        : {abs(predicted_area - actual_area) / actual_area * 100:.2f}%")

plt.tight_layout()
plt.show()
