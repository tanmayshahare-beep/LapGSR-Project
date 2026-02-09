import numpy as np

def generate_discrete_circle(n, radius, center=(0, 0)):
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = center[0] + radius * np.cos(angles)
    y = center[1] + radius * np.sin(angles)
    points = np.column_stack((x, y))
    return points

def count_pairs_brute_force(points, radius):
    count = 0
    n = len(points)
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(points[i] - points[j])  # Calculate Euclidean distance
            if dist > radius:
                count += 1
    return count

# Parameters
n = 20000  # Number of points
radius = 8

# Generate points
points = generate_discrete_circle(n, radius)

# Count pairs with distance greater than radius
print("Counting pairs with brute-force method...")
count = count_pairs_brute_force(points, radius)
total_pairs = n * (n - 1) // 2

print(f"Total pairs: {total_pairs:,}")
print(f"Pairs with distance > {radius}: {count:,}")
print(f"Percentage: {100 * count / total_pairs:.2f}%")
