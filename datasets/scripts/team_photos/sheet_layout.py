"""Recorded geometry of the 20-code print sheet."""

# ---- The printed sheet (pixel positions in qr_codes_to_print.png) ----
# Only change these if you redesign the sheet.
SHEET_W, SHEET_H = 1545, 1999
MARKER_SIZE = 130
MARKER_TOP_LEFT = {0: (24, 59), 1: (1390, 59), 2: (24, 1810), 3: (1390, 1810)}  # id: (x, y)
COLS, ROWS = 4, 5            # QR codes are numbered in reading order: 1 top-left, 2 to its right...
QR_X0, QR_Y0 = 169, 234      # top-left corner of QR number 1
QR_PITCH = 324.25            # distance from one QR to the next
QR_SIZE = 235
