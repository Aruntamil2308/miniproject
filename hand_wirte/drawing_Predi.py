import pygame
import sys
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# =====================
# LOAD TRAINED MODEL
# =====================
model = load_model(
    r"C:\Users\jegan\OneDrive\Desktop\traning\mini project\Data\hand_wirte\mnist_model.h5"
)

# =====================
# PYGAME SETUP
# =====================
pygame.init()

WINDOW_SIZE = 280        # 28 x 10
PIXEL_SIZE = 10
GRID_SIZE = 28

screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
pygame.display.set_caption("Handwritten Digit Recognition")

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)

screen.fill(BLACK)
clock = pygame.time.Clock()

# Canvas for digit (28x28)
canvas = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)

# =====================
# DRAW FUNCTION (THICK BRUSH)
# =====================
def draw(pos):
    x, y = pos
    col = x // PIXEL_SIZE
    row = y // PIXEL_SIZE

    for i in range(-1, 2):
        for j in range(-1, 2):
            r = row + i
            c = col + j
            if 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE:
                canvas[r][c] = 255
                pygame.draw.rect(
                    screen,
                    WHITE,
                    (c * PIXEL_SIZE, r * PIXEL_SIZE, PIXEL_SIZE, PIXEL_SIZE)
                )

# =====================
# PREPROCESS + PREDICT
# =====================
def predict_digit():
    img = canvas.copy()

    # Find digit pixels
    coords = np.column_stack(np.where(img > 0))
    if coords.size == 0:
        print("⚠️ Draw a digit first")
        return

    # Bounding box
    y_min, x_min = coords.min(0)
    y_max, x_max = coords.max(0)
    digit = img[y_min:y_max+1, x_min:x_max+1]

    # Resize to MNIST style
    digit = cv2.resize(digit, (20, 20), interpolation=cv2.INTER_AREA)

    # Pad to 28x28
    padded = np.zeros((28, 28), dtype=np.uint8)
    padded[4:24, 4:24] = digit

    # Blur + normalize
    padded = cv2.GaussianBlur(padded, (5, 5), 0)
    padded = padded / 255.0
    padded = padded.reshape(1, 28, 28, 1)

    # Predict
    pred = model.predict(padded, verbose=0)
    digit_pred = np.argmax(pred)

    print("✅ Predicted Digit:", digit_pred)

# =====================
# MAIN LOOP
# =====================
drawing = False
running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.MOUSEBUTTONDOWN:
            drawing = True

        elif event.type == pygame.MOUSEBUTTONUP:
            drawing = False

        elif event.type == pygame.MOUSEMOTION and drawing:
            draw(event.pos)

        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_c:
                screen.fill(BLACK)
                canvas.fill(0)
                print("🧹 Canvas cleared")

            elif event.key == pygame.K_p:
                predict_digit()

    pygame.display.update()
    clock.tick(60)

pygame.quit()
sys.exit()
