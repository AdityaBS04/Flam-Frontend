import "./style.css";
import { SelectionManager } from "./ui-utils.js";
import { EvaluationManager } from "./evaluation-manager.js";

export interface Point {
  x: number;
  y: number;
}

export interface DetectedShape {
  type: "circle" | "triangle" | "rectangle" | "pentagon" | "star";
  confidence: number;
  boundingBox: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
  center: Point;
  area: number;
}

export interface DetectionResult {
  shapes: DetectedShape[];
  processingTime: number;
  imageWidth: number;
  imageHeight: number;
}

export class ShapeDetector {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d")!;
  }

  /**
   * MAIN ALGORITHM TO IMPLEMENT
   * Method for detecting shapes in an image
   * @param imageData - ImageData from canvas
   * @returns Promise<DetectionResult> - Detection results
   */
  async detectShapes(imageData: ImageData): Promise<DetectionResult> {
    const startTime = performance.now();

    // STEP 1: Grayscale Conversion
    const gray = this.toGrayscale(imageData);

    // STEP 2: Binary Thresholding
    const binary = this.binaryThreshold(gray, 128);

    // STEP 3: Morphological Erosion
    const eroded = this.applyErosion(binary, imageData.width, imageData.height, 1);

    // STEP 4: Gaussian Blur
    const blurred = this.gaussianBlur(eroded, imageData.width, imageData.height);

    // STEP 5: Sobel Edge Detection
    const edges = this.sobelEdgeDetection(blurred, imageData.width, imageData.height, 80);

    // STEP 6: Contour Detection
    const contours = this.findContours(edges, imageData.width, imageData.height);
    console.log(`\n=== CONTOUR DETECTION ===`);
    console.log(`Total contours found: ${contours.length}`);
    contours.forEach((c, i) => {
      console.log(`  Contour ${i + 1}: ${c.length} points`);
    });

    // STEP 7: Shape Classification
    const shapes: DetectedShape[] = [];
    for (let i = 0; i < contours.length; i++) {
      const contour = contours[i];

      // Since we're using convex hull, we have fewer points
      // So we check based on the actual shape size, not just point count
      if (contour.length < 3) {
        console.log(`\nContour ${i + 1}: SKIPPED (too few points: ${contour.length} < 3)`);
        continue;
      }

      console.log(`\n=== CLASSIFYING CONTOUR ${i + 1} ===`);
      const shape = this.classifyShape(contour, imageData.width, imageData.height);
      if (shape) {
        console.log(`✓ Shape detected: ${shape.type.toUpperCase()}`);
        shapes.push(shape);
      } else {
        console.log(`✗ Shape rejected (too small or invalid)`);
      }
    }

    const processingTime = performance.now() - startTime;

    return {
      shapes,
      processingTime,
      imageWidth: imageData.width,
      imageHeight: imageData.height,
    };
  }

  // === STEP 1: GRAYSCALE CONVERSION ===
  private toGrayscale(imageData: ImageData): number[] {
    const gray: number[] = [];
    const data = imageData.data;

    for (let i = 0; i < data.length; i += 4) {
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      // Standard luminance formula
      gray.push(0.299 * r + 0.587 * g + 0.114 * b);
    }

    return gray;
  }

  // === STEP 2: BINARY THRESHOLDING ===
  private binaryThreshold(gray: number[], threshold: number): number[] {
    return gray.map(val => val < threshold ? 0 : 255);
  }

  // === STEP 3: MORPHOLOGICAL EROSION ===
  private applyErosion(binary: number[], width: number, height: number, iterations: number): number[] {
    let result = binary.slice();

    for (let iter = 0; iter < iterations; iter++) {
      const temp = result.slice();

      for (let y = 1; y < height - 1; y++) {
        for (let x = 1; x < width - 1; x++) {
          const idx = y * width + x;

          if (result[idx] === 0) {
            // Check 8-connected neighbors
            let allBlack = true;
            for (let dy = -1; dy <= 1; dy++) {
              for (let dx = -1; dx <= 1; dx++) {
                const nidx = (y + dy) * width + (x + dx);
                if (result[nidx] !== 0) {
                  allBlack = false;
                  break;
                }
              }
              if (!allBlack) break;
            }

            if (!allBlack) {
              temp[idx] = 255; // Erode (remove black pixel)
            }
          }
        }
      }

      result = temp;
    }

    return result;
  }

  // === STEP 4: GAUSSIAN BLUR ===
  private gaussianBlur(gray: number[], width: number, height: number): number[] {
    // 3x3 Gaussian kernel
    const kernel = [
      1/16, 2/16, 1/16,
      2/16, 4/16, 2/16,
      1/16, 2/16, 1/16
    ];

    const blurred: number[] = new Array(gray.length).fill(0);

    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        let sum = 0;
        for (let ky = -1; ky <= 1; ky++) {
          for (let kx = -1; kx <= 1; kx++) {
            const idx = (y + ky) * width + (x + kx);
            const kidx = (ky + 1) * 3 + (kx + 1);
            sum += gray[idx] * kernel[kidx];
          }
        }
        blurred[y * width + x] = sum;
      }
    }

    return blurred;
  }

  // === STEP 5: SOBEL EDGE DETECTION ===
  private sobelEdgeDetection(gray: number[], width: number, height: number, edgeThreshold: number): number[] {
    const edges: number[] = new Array(gray.length).fill(0);

    // Sobel kernels
    const sobelX = [-1, 0, 1, -2, 0, 2, -1, 0, 1];
    const sobelY = [-1, -2, -1, 0, 0, 0, 1, 2, 1];

    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        let gx = 0, gy = 0;

        for (let ky = -1; ky <= 1; ky++) {
          for (let kx = -1; kx <= 1; kx++) {
            const idx = (y + ky) * width + (x + kx);
            const kidx = (ky + 1) * 3 + (kx + 1);
            gx += gray[idx] * sobelX[kidx];
            gy += gray[idx] * sobelY[kidx];
          }
        }

        const magnitude = Math.sqrt(gx * gx + gy * gy);
        edges[y * width + x] = magnitude > edgeThreshold ? 255 : 0;
      }
    }

    return edges;
  }

  // === STEP 6: CONTOUR DETECTION ===
  private findContours(edges: number[], width: number, height: number): Point[][] {
    const visited = new Array(edges.length).fill(false);
    const contours: Point[][] = [];
    const margin = 5;

    // Invert edges: find contours on white edges against black background
    const edgesInverted = edges.map(val => 255 - val);

    for (let y = margin; y < height - margin; y++) {
      for (let x = margin; x < width - margin; x++) {
        const idx = y * width + x;
        if (edgesInverted[idx] > 127 && !visited[idx]) {
          const contour = this.traceContour(edgesInverted, visited, x, y, width, height);

          if (contour.length === 0) continue;

          // Check if touches boundary
          const touchesBoundary = contour.some(p =>
            p.x < margin || p.x >= width - margin ||
            p.y < margin || p.y >= height - margin
          );

          if (touchesBoundary) continue;

          // Check if too large (likely the outer frame)
          const minX = Math.min(...contour.map(p => p.x));
          const maxX = Math.max(...contour.map(p => p.x));
          const minY = Math.min(...contour.map(p => p.y));
          const maxY = Math.max(...contour.map(p => p.y));
          const boxArea = (maxX - minX) * (maxY - minY);
          const imageArea = width * height;

          if (boxArea > imageArea * 0.8) continue;

          // Check for duplicates (inner/outer edges)
          let isDuplicate = false;
          for (let i = 0; i < contours.length; i++) {
            const existing = contours[i];
            const centerX = contour.reduce((sum, p) => sum + p.x, 0) / contour.length;
            const centerY = contour.reduce((sum, p) => sum + p.y, 0) / contour.length;
            const existingCenterX = existing.reduce((sum, p) => sum + p.x, 0) / existing.length;
            const existingCenterY = existing.reduce((sum, p) => sum + p.y, 0) / existing.length;

            const distance = Math.sqrt(
              (centerX - existingCenterX) ** 2 + (centerY - existingCenterY) ** 2
            );

            if (distance < 20) {
              isDuplicate = true;
              if (contour.length > existing.length) {
                contours[i] = contour; // Keep longer contour
              }
              break;
            }
          }

          if (!isDuplicate) {
            contours.push(contour);
          }
        }
      }
    }

    return contours;
  }

  private traceContour(edges: number[], visited: boolean[], startX: number, startY: number, width: number, height: number): Point[] {
    // First, collect all connected edge pixels using BFS
    const allPoints: Point[] = [];
    const queue: Point[] = [{ x: startX, y: startY }];

    while (queue.length > 0) {
      const point = queue.shift()!;
      const idx = point.y * width + point.x;

      if (visited[idx]) continue;
      if (point.x < 0 || point.x >= width || point.y < 0 || point.y >= height) continue;
      if (edges[idx] <= 127) continue;

      visited[idx] = true;
      allPoints.push(point);

      // 8-connected neighbors
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          queue.push({ x: point.x + dx, y: point.y + dy });
        }
      }
    }

    if (allPoints.length === 0) return [];

    // Get convex hull
    const hull = this.convexHull(allPoints);

    // Calculate solidity to detect concave shapes (stars)
    const hullArea = this.calculatePolygonArea(hull);
    const actualArea = allPoints.length; // Approximate area by pixel count
    const solidity = actualArea / hullArea;

    // If solidity is low (< 0.8), the shape is concave (likely a star)
    // Store this information by adding a property to the hull
    (hull as any).isConcave = solidity < 0.8;
    (hull as any).solidity = solidity;

    return hull;
  }

  // Graham scan algorithm for convex hull
  private convexHull(points: Point[]): Point[] {
    if (points.length < 3) return points;

    // Find the bottom-most point (or left-most if tie)
    let start = points[0];
    for (const p of points) {
      if (p.y > start.y || (p.y === start.y && p.x < start.x)) {
        start = p;
      }
    }

    // Sort points by polar angle with respect to start point
    const sorted = points.slice().sort((a, b) => {
      if (a === start) return -1;
      if (b === start) return 1;

      const angleA = Math.atan2(a.y - start.y, a.x - start.x);
      const angleB = Math.atan2(b.y - start.y, b.x - start.x);

      if (Math.abs(angleA - angleB) < 1e-9) {
        // If same angle, sort by distance
        const distA = (a.x - start.x) ** 2 + (a.y - start.y) ** 2;
        const distB = (b.x - start.x) ** 2 + (b.y - start.y) ** 2;
        return distA - distB;
      }

      return angleA - angleB;
    });

    // Build convex hull
    const hull: Point[] = [];

    for (const point of sorted) {
      while (hull.length >= 2) {
        const cross = this.crossProduct(hull[hull.length - 2], hull[hull.length - 1], point);
        if (cross <= 0) {
          hull.pop();
        } else {
          break;
        }
      }
      hull.push(point);
    }

    return hull;
  }

  private crossProduct(o: Point, a: Point, b: Point): number {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  }

  // === STEP 7: SHAPE CLASSIFICATION ===
  private classifyShape(contour: Point[], imageWidth: number, imageHeight: number): DetectedShape | null {
    // Calculate bounding box
    const minX = Math.min(...contour.map(p => p.x));
    const maxX = Math.max(...contour.map(p => p.x));
    const minY = Math.min(...contour.map(p => p.y));
    const maxY = Math.max(...contour.map(p => p.y));

    const width = maxX - minX;
    const height = maxY - minY;

    if (width < 10 || height < 10) return null; // Too small

    // Calculate area using Shoelace formula
    const area = this.calculatePolygonArea(contour);

    if (area < 100) return null; // Too small area

    const center = {
      x: (minX + maxX) / 2,
      y: (minY + maxY) / 2
    };

    // Calculate perimeter
    let perimeter = 0;
    for (let i = 0; i < contour.length; i++) {
      const p1 = contour[i];
      const p2 = contour[(i + 1) % contour.length];
      perimeter += Math.sqrt((p2.x - p1.x) ** 2 + (p2.y - p1.y) ** 2);
    }

    // Circularity: 4π * Area / Perimeter²
    const circularity = (4 * Math.PI * area) / (perimeter * perimeter);

    // Approximate polygon with epsilon = 0.03 * perimeter
    const epsilon = perimeter * 0.03;
    const approx = this.douglasPeucker(contour, epsilon);
    const vertices = approx.length;

    // Check if shape is concave (star detection)
    const isConcave = (contour as any).isConcave || false;
    const solidity = (contour as any).solidity || 1.0;

    console.log(`  Contour points: ${contour.length}`);
    console.log(`  Area: ${area.toFixed(1)}px²`);
    console.log(`  Perimeter: ${perimeter.toFixed(1)}`);
    console.log(`  Circularity: ${circularity.toFixed(3)}`);
    console.log(`  Solidity: ${solidity.toFixed(3)} ${isConcave ? '(CONCAVE)' : ''}`);
    console.log(`  Epsilon: ${epsilon.toFixed(2)}`);
    console.log(`  Vertices after Douglas-Peucker: ${vertices}`);

    // MANUAL CLASSIFICATION RULES (matching notebook exactly)
    let type: DetectedShape["type"];
    let confidence = 0.8;

    // STEP 1: Initial detection based on raw metrics
    // Check vertices with special rules
    let initialDetection: string;
    if (vertices === 9) {
      // 9 vertices after Douglas-Peucker = circle
      initialDetection = "circle";
    } else if (vertices === 5 && isConcave) {
      // 5 vertices AND concave = star
      initialDetection = "star";
    } else if (vertices === 5 && circularity < 0.8) {
      // 5 vertices with low circularity = likely rectangle (Douglas-Peucker kept extra point)
      initialDetection = "rectangle";
    } else if (vertices === 5) {
      // 5 vertices AND high circularity = pentagon
      initialDetection = "pentagon";
    } else if (vertices === 3) {
      initialDetection = "triangle";
    } else if (vertices === 4) {
      initialDetection = "rectangle";
    } else if (vertices >= 6) {
      initialDetection = "star";
    } else if (circularity > 0.8) {
      // High circularity fallback
      initialDetection = "circle";
    } else {
      initialDetection = "unknown";
    }

    console.log(`  Initial detection: ${initialDetection.toUpperCase()}`);

    // Use initial detection directly (convex hull works correctly now)
    if (initialDetection === "circle") {
      type = "circle";
      confidence = 0.9;
    } else if (initialDetection === "triangle") {
      type = "triangle";
      confidence = 0.9;
    } else if (initialDetection === "rectangle") {
      type = "rectangle";
      confidence = 0.85;
    } else if (initialDetection === "pentagon") {
      type = "pentagon";
      confidence = 0.85;
    } else if (initialDetection === "star") {
      type = "star";
      confidence = 0.8;
    } else {
      // Fallback for unknown shapes
      type = "circle";
      confidence = 0.6;
    }

    console.log(`  Final shape: ${type.toUpperCase()}`);
    console.log(`  Confidence: ${(confidence * 100).toFixed(1)}%`);

    return {
      type,
      confidence,
      boundingBox: { x: minX, y: minY, width, height },
      center,
      area
    };
  }

  // Douglas-Peucker polygon approximation
  private douglasPeucker(points: Point[], epsilon: number): Point[] {
    if (points.length < 3) return points;

    // Find the point with maximum distance from line
    let maxDist = 0;
    let maxIndex = 0;
    const end = points.length - 1;

    for (let i = 1; i < end; i++) {
      const dist = this.perpendicularDistance(points[i], points[0], points[end]);
      if (dist > maxDist) {
        maxDist = dist;
        maxIndex = i;
      }
    }

    // If max distance is greater than epsilon, recursively simplify
    if (maxDist > epsilon) {
      const left = this.douglasPeucker(points.slice(0, maxIndex + 1), epsilon);
      const right = this.douglasPeucker(points.slice(maxIndex), epsilon);
      return left.slice(0, -1).concat(right);
    } else {
      // Return only endpoints if all points are within epsilon
      return [points[0], points[end]];
    }
  }

  private perpendicularDistance(point: Point, lineStart: Point, lineEnd: Point): number {
    const dx = lineEnd.x - lineStart.x;
    const dy = lineEnd.y - lineStart.y;
    const norm = Math.sqrt(dx * dx + dy * dy);
    if (norm === 0) return Math.sqrt((point.x - lineStart.x) ** 2 + (point.y - lineStart.y) ** 2);

    const dist = Math.abs(dy * point.x - dx * point.y + lineEnd.x * lineStart.y - lineEnd.y * lineStart.x) / norm;
    return dist;
  }

  // Calculate polygon area using Shoelace formula
  private calculatePolygonArea(points: Point[]): number {
    let area = 0;
    for (let i = 0; i < points.length; i++) {
      const j = (i + 1) % points.length;
      area += points[i].x * points[j].y;
      area -= points[j].x * points[i].y;
    }
    return Math.abs(area) / 2;
  }

  loadImage(file: File): Promise<ImageData> {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        this.canvas.width = img.width;
        this.canvas.height = img.height;
        this.ctx.drawImage(img, 0, 0);
        const imageData = this.ctx.getImageData(0, 0, img.width, img.height);
        resolve(imageData);
      };
      img.onerror = reject;
      img.src = URL.createObjectURL(file);
    });
  }
}

class ShapeDetectionApp {
  private detector: ShapeDetector;
  private imageInput: HTMLInputElement;
  private resultsDiv: HTMLDivElement;
  private testImagesDiv: HTMLDivElement;
  private evaluateButton: HTMLButtonElement;
  private evaluationResultsDiv: HTMLDivElement;
  private selectionManager: SelectionManager;
  private evaluationManager: EvaluationManager;

  constructor() {
    const canvas = document.getElementById(
      "originalCanvas"
    ) as HTMLCanvasElement;
    this.detector = new ShapeDetector(canvas);

    this.imageInput = document.getElementById("imageInput") as HTMLInputElement;
    this.resultsDiv = document.getElementById("results") as HTMLDivElement;
    this.testImagesDiv = document.getElementById(
      "testImages"
    ) as HTMLDivElement;
    this.evaluateButton = document.getElementById(
      "evaluateButton"
    ) as HTMLButtonElement;
    this.evaluationResultsDiv = document.getElementById(
      "evaluationResults"
    ) as HTMLDivElement;

    this.selectionManager = new SelectionManager();
    this.evaluationManager = new EvaluationManager(
      this.detector,
      this.evaluateButton,
      this.evaluationResultsDiv
    );

    this.setupEventListeners();
    this.loadTestImages().catch(console.error);
  }

  private setupEventListeners(): void {
    this.imageInput.addEventListener("change", async (event) => {
      const file = (event.target as HTMLInputElement).files?.[0];
      if (file) {
        await this.processImage(file);
      }
    });

    this.evaluateButton.addEventListener("click", async () => {
      const selectedImages = this.selectionManager.getSelectedImages();
      await this.evaluationManager.runSelectedEvaluation(selectedImages);
    });
  }

  private async processImage(file: File): Promise<void> {
    try {
      this.resultsDiv.innerHTML = "<p>Processing...</p>";

      const imageData = await this.detector.loadImage(file);
      const results = await this.detector.detectShapes(imageData);

      this.displayResults(results);
    } catch (error) {
      this.resultsDiv.innerHTML = `<p>Error: ${error}</p>`;
    }
  }

  private displayResults(results: DetectionResult): void {
    const { shapes, processingTime } = results;

    let html = `
      <p><strong>Processing Time:</strong> ${processingTime.toFixed(2)}ms</p>
      <p><strong>Shapes Found:</strong> ${shapes.length}</p>
    `;

    if (shapes.length > 0) {
      html += "<h4>Detected Shapes:</h4><ul>";
      shapes.forEach((shape) => {
        html += `
          <li>
            <strong>${
              shape.type.charAt(0).toUpperCase() + shape.type.slice(1)
            }</strong><br>
            Confidence: ${(shape.confidence * 100).toFixed(1)}%<br>
            Center: (${shape.center.x.toFixed(1)}, ${shape.center.y.toFixed(
          1
        )})<br>
            Area: ${shape.area.toFixed(1)}px²
          </li>
        `;
      });
      html += "</ul>";
    } else {
      html +=
        "<p>No shapes detected. Please implement the detection algorithm.</p>";
    }

    this.resultsDiv.innerHTML = html;
  }

  private async loadTestImages(): Promise<void> {
    try {
      const module = await import("./test-images-data.js");
      const testImages = module.testImages;
      const imageNames = module.getAllTestImageNames();

      let html =
        '<h4>Click to upload your own image or use test images for detection. Right-click test images to select/deselect for evaluation:</h4><div class="evaluation-controls"><button id="selectAllBtn">Select All</button><button id="deselectAllBtn">Deselect All</button><span class="selection-info">0 images selected</span></div><div class="test-images-grid">';

      // Add upload functionality as first grid item
      html += `
        <div class="test-image-item upload-item" onclick="triggerFileUpload()">
          <div class="upload-icon">📁</div>
          <div class="upload-text">Upload Image</div>
          <div class="upload-subtext">Click to select file</div>
        </div>
      `;

      imageNames.forEach((imageName) => {
        const dataUrl = testImages[imageName as keyof typeof testImages];
        const displayName = imageName
          .replace(/[_-]/g, " ")
          .replace(/\.(svg|png)$/i, "");
        html += `
          <div class="test-image-item" data-image="${imageName}" 
               onclick="loadTestImage('${imageName}', '${dataUrl}')" 
               oncontextmenu="toggleImageSelection(event, '${imageName}')">
            <img src="${dataUrl}" alt="${imageName}">
            <div>${displayName}</div>
          </div>
        `;
      });

      html += "</div>";
      this.testImagesDiv.innerHTML = html;

      this.selectionManager.setupSelectionControls();

      (window as any).loadTestImage = async (name: string, dataUrl: string) => {
        try {
          const response = await fetch(dataUrl);
          const blob = await response.blob();
          const file = new File([blob], name, { type: "image/svg+xml" });

          const imageData = await this.detector.loadImage(file);
          const results = await this.detector.detectShapes(imageData);
          this.displayResults(results);

          console.log(`Loaded test image: ${name}`);
        } catch (error) {
          console.error("Error loading test image:", error);
        }
      };

      (window as any).toggleImageSelection = (
        event: MouseEvent,
        imageName: string
      ) => {
        event.preventDefault();
        this.selectionManager.toggleImageSelection(imageName);
      };

      // Add upload functionality
      (window as any).triggerFileUpload = () => {
        this.imageInput.click();
      };
    } catch (error) {
      this.testImagesDiv.innerHTML = `
        <p>Test images not available. Run 'node convert-svg-to-png.js' to generate test image data.</p>
        <p>SVG files are available in the test-images/ directory.</p>
      `;
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  new ShapeDetectionApp();
});