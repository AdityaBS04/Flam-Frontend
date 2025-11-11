## Algorithm Explanation: Shape Detection Pipeline

The shape detection algorithm in [main.ts](src/main.ts) implements a comprehensive 7-step computer vision pipeline. Here's how each step works:

### **STEP 1: Grayscale Conversion** ([main.ts:104-117](src/main.ts#L104-L117))

**Purpose:** Simplify the image by converting from RGB color to grayscale intensity values.

**Why it's used:**
- Reduces data from 3 channels (R, G, B) to 1 channel (intensity)
- Makes subsequent processing faster and simpler
- Shape detection doesn't require color information

**How it works:**
- Uses the **luminance formula**: `0.299*R + 0.587*G + 0.114*B`
- This formula weights green more heavily because human eyes are most sensitive to green light
- Produces a single intensity value (0-255) for each pixel

**Example:** A red pixel (255, 0, 0) becomes `0.299 * 255 = 76.245` (dark gray)

---

### **STEP 2: Binary Thresholding** ([main.ts:119-122](src/main.ts#L119-L122))

**Purpose:** Convert grayscale image to pure black and white (binary image).

**Why it's used:**
- Separates foreground (shapes) from background
- Makes edge detection more reliable
- Reduces complexity from 256 gray levels to just 2 values

**How it works:**
- Applies a threshold of **128** (middle of 0-255 range)
- Pixels below 128 → 0 (black)
- Pixels ≥ 128 → 255 (white)

**Result:** Clear separation between shapes and background

---

### **STEP 3: Morphological Erosion** ([main.ts:124-160](src/main.ts#L124-L160))

**Purpose:** Clean up the binary image by removing small noise and thin connections.

**Why it's used:**
- Removes single-pixel noise that could create false edges
- Breaks thin connections between shapes
- Smooths shape boundaries
- Makes shapes more distinct

**How it works:**
- Uses **8-connected neighborhood** (checks all 8 surrounding pixels)
- For each black pixel, checks if ALL neighbors are black
- If any neighbor is white, erodes (removes) the black pixel
- Runs for 1 iteration

**Effect:** Shrinks shapes slightly but removes noise and clarifies boundaries

---

### **STEP 4: Gaussian Blur** ([main.ts:162-188](src/main.ts#L162-L188))

**Purpose:** Smooth the image to reduce noise and improve edge detection.

**Why it's used:**
- Reduces high-frequency noise that causes false edges
- Creates smoother gradients for better edge detection
- Prevents Sobel operator from detecting noise as edges

**How it works:**
- Uses a **3×3 Gaussian kernel:**
```
1/16  2/16  1/16
2/16  4/16  2/16
1/16  2/16  1/16
```
- Center pixel weighted most heavily (4/16)
- Neighbors weighted less (2/16 for adjacent, 1/16 for diagonal)
- Each pixel becomes weighted average of its neighborhood

**Effect:** Image appears slightly blurred, but edges remain intact

---

### **STEP 5: Sobel Edge Detection** ([main.ts:190-217](src/main.ts#L190-L217))

**Purpose:** Detect edges by finding areas of rapid intensity change.

**Why it's used:**
- Shape boundaries appear as edges (transitions from dark to light)
- Sobel operator is robust and finds both horizontal and vertical edges
- Produces magnitude values showing edge strength

**How it works:**

1. **Applies two 3×3 Sobel kernels:**
   - **Horizontal (Gx):** Detects vertical edges
     ```
     -1  0  +1
     -2  0  +2
     -1  0  +1
     ```
   - **Vertical (Gy):** Detects horizontal edges
     ```
     -1  -2  -1
      0   0   0
     +1  +2  +1
     ```

2. **Calculates gradient magnitude:**
   ```
   magnitude = √(Gx² + Gy²)
   ```
   This gives edge strength regardless of direction

3. **Applies threshold (80):**
   - Magnitude > 80 → Edge pixel (255)
   - Magnitude ≤ 80 → Non-edge (0)

**Result:** Binary edge map showing shape outlines

---

### **STEP 6: Contour Detection** ([main.ts:219-327](src/main.ts#L219-L327))

**Purpose:** Find connected sequences of edge pixels forming shape boundaries.

**Why it's used:**
- Groups edge pixels into coherent shape outlines
- Provides ordered list of points describing each shape
- Enables shape analysis and classification

**How it works:**

#### 6A: Edge Tracing ([main.ts:286-327](src/main.ts#L286-L327))
1. **Inverts edge map** (find white edges on black background)
2. **Uses Breadth-First Search (BFS):**
   - Starts at each unvisited edge pixel
   - Explores 8-connected neighbors
   - Marks visited pixels to avoid duplicates
3. **Collects all connected edge pixels** into a point array

#### 6B: Convex Hull ([main.ts:329-375](src/main.ts#L329-L375))
**Purpose:** Simplify contour by finding the smallest convex polygon containing all points.

**Algorithm (Graham Scan):**
1. **Find starting point:** Bottom-most (or left-most if tied)
2. **Sort points by polar angle** from start point
3. **Build hull:**
   - Add points one by one
   - Use cross product to check if turn is counter-clockwise
   - Remove points that create clockwise turns (concave sections)

**Why convex hull?**
- Reduces thousands of edge pixels to just the corner vertices
- Makes shape classification much simpler
- Triangle → 3 vertices, Rectangle → 4 vertices, etc.

#### 6C: Concavity Detection ([main.ts:316-326](src/main.ts#L316-L326))
**Purpose:** Identify concave shapes (stars) before simplification.

**Method:**
- Calculates **solidity ratio:** `actual_area / convex_hull_area`
- Solidity < 0.8 → Shape is concave (likely a star)
- Stores this flag for later classification

#### 6D: Filtering ([main.ts:236-278](src/main.ts#L236-L278))
Removes invalid contours:
- **Boundary touching:** Shapes touching image edges (likely cut off)
- **Too large:** Contours > 80% of image (likely the outer frame)
- **Duplicates:** Multiple contours with centers < 20 pixels apart

**Result:** Clean list of valid contours, each as an array of vertex points

---

### **STEP 7: Shape Classification** ([main.ts:381-498](src/main.ts#L381-L498))

**Purpose:** Identify shape type based on geometric properties.

**Key Measurements:**

1. **Bounding Box** ([main.ts:383-391](src/main.ts#L383-L391))
   - Min/max X and Y coordinates
   - Width and height
   - Filters out shapes < 10×10 pixels

2. **Area** ([main.ts:395](src/main.ts#L395), [main.ts:539-547](src/main.ts#L539-L547))
   - Uses **Shoelace formula:**
     ```
     Area = ½|Σ(xi×yi+1 - xi+1×yi)|
     ```
   - Calculates polygon area from vertices
   - Filters out shapes < 100 px²

3. **Perimeter** ([main.ts:404-410](src/main.ts#L404-L410))
   - Sum of distances between consecutive vertices
   - Uses Euclidean distance formula

4. **Circularity** ([main.ts:412-413](src/main.ts#L412-L413))
   - Formula: `4π × Area / Perimeter²`
   - Perfect circle = 1.0
   - Lower values = less circular
   - Used to distinguish circles from polygons

5. **Douglas-Peucker Approximation** ([main.ts:416-418](src/main.ts#L416-L418), [main.ts:500-526](src/main.ts#L500-L526))
   **Purpose:** Simplify contour to find number of vertices.

   **How it works:**
   - Sets epsilon = 3% of perimeter
   - Recursively removes points within epsilon distance from line segments
   - Keeps only significant corner points

   **Result:** Approximate vertex count (3 for triangle, 4 for rectangle, etc.)

#### Classification Rules ([main.ts:432-486](src/main.ts#L432-L486))

The algorithm uses a decision tree based on measured properties:

```
IF vertices = 9 AND high circularity
   → CIRCLE (many vertices after Douglas-Peucker)

ELSE IF vertices = 5 AND isConcave (solidity < 0.8)
   → STAR (5-pointed star is concave)

ELSE IF vertices = 5 AND circularity < 0.8
   → RECTANGLE (likely Douglas-Peucker kept extra point)

ELSE IF vertices = 5 AND circularity > 0.8
   → PENTAGON (convex 5-sided polygon)

ELSE IF vertices = 3
   → TRIANGLE

ELSE IF vertices = 4
   → RECTANGLE

ELSE IF vertices ≥ 6
   → STAR (complex polygon)

ELSE IF circularity > 0.8
   → CIRCLE (fallback for round shapes)

ELSE
   → UNKNOWN (low confidence)
```

**Confidence Scores:**
- Circle: 0.9 (high confidence)
- Triangle: 0.9 (simple, reliable)
- Rectangle: 0.85 (slight ambiguity with squares)
- Pentagon: 0.85 (can be confused with stars)
- Star: 0.8 (most complex shape)
- Unknown: 0.6 (low confidence fallback)

---

## Why These Operations Work Together

1. **Grayscale + Threshold:** Simplifies to binary (shapes vs. background)
2. **Erosion:** Removes noise that would create false edges
3. **Gaussian Blur:** Smooths remaining noise before edge detection
4. **Sobel Edge Detection:** Finds precise shape boundaries
5. **Contour Detection:** Groups edge pixels into shape outlines
6. **Convex Hull:** Simplifies contours to vertices
7. **Classification:** Uses vertex count + geometric properties to identify shapes

Each step builds on the previous one, progressively transforming the raw image into classified shapes with confidence scores.

---

