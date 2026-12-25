package com.example.sudoku;

import android.app.Activity;
import android.content.Context;
import android.util.AttributeSet;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.InsetDrawable;
import android.graphics.drawable.StateListDrawable;
import android.os.Bundle;
import android.os.SystemClock;
import java.util.Locale;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.ImageButton;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

public class MainActivity extends Activity {

    private static final int SIZE = 9;
    private static final int CELLS = 81;
    private static final int MAX_UNDO = 100;
    private static final int FULL_MASK = 0x1FF;

    // Neutral charcoal theme with muted cobalt accents. Grid lines stay above highlights.
    private static final int BACKGROUND = Color.rgb(25, 27, 29);
    private static final int SURFACE = Color.rgb(25, 27, 29);
    private static final int INK = Color.rgb(248, 248, 248);
    private static final int MUTED = Color.rgb(208, 211, 214);
    private static final int BLUE = 0xFF8299ED;
    private static final int ON_BLUE = BACKGROUND;
    private static final int BORDER = 0xFF3C4043;
    private static final int PAD_BORDER = 0xFF414548;
    private static final int GRID_OUTLINE = BLUE;
    private static final int CLUE_BG = Color.rgb(25, 27, 29);
    private static final int RED = Color.rgb(195, 123, 132);
    private static final int RED_LIGHT = Color.rgb(60, 37, 40);
    private static final int GREEN = Color.rgb(134, 227, 177);
    private static final int GREEN_DARK = Color.rgb(24, 59, 48);

    // Nine annotation colors, with muted and selected versions.
    private static final int[] MARK_COLORS = {
        0xFF68404C, 0xFF715039, 0xFF706038, 0xFF52663C, 0xFF356356,
        0xFF326471, 0xFF3D5089, 0xFF59477A, 0xFF704B70
    };
    private static final int[] ACTIVE_COLORS = {
        0xFFB45C70, 0xFFBA8151, 0xFFB69C4D, 0xFF80A35B, 0xFF51A88B,
        0xFF4B9EB5, 0xFF637ED0, 0xFF9475C4, 0xFFB779AE
    };
    private static final String[] COLOR_NAMES = {
        "Rose", "Orange", "Gold", "Lime", "Green", "Teal", "Cobalt", "Violet", "Pink"
    };

    // A slightly heavier, clean Android system sans-serif for digits.
    private static Typeface numberTypeface() {
        if (android.os.Build.VERSION.SDK_INT >= 28) {
            return Typeface.create(Typeface.create("sans-serif", Typeface.NORMAL), 500, false);
        }
        return Typeface.create("sans-serif-medium", Typeface.NORMAL);
    }

    private enum Tool { NUMBER, NOTES, ERASE }

    // All boards use row-major indexing: row * 9 + column.
    private int[] board = new int[CELLS];
    private int[] givens = new int[CELLS];
    private int[] editorNotes = new int[CELLS];
    private int[] notes = new int[CELLS]; // Bit 0 = note 1, bit 8 = note 9.
    // Two color slots per cell, packed into the low and high four bits.
    private int[] marks = new int[CELLS];
    private int[] editorMarks = new int[CELLS];
    private boolean colorMode = false;
    private int selectedColor = 0;
    private boolean[] conflicts = new boolean[CELLS];

    private boolean editing = true;
    private int selectedNumber = 1;
    private Tool tool = Tool.NUMBER;

    private final ArrayDeque<Snapshot> undoHistory = new ArrayDeque<>();

    private BoardView boardView;
    private final PadKey[] numberButtons = new PadKey[SIZE];
    private PadKey eraseKey;
    private Button primaryAction;
    private ImageButton notesButton, undoButton, colorButton;
    private ImageButton backButton;
    private TextView puzzleStatus, timerText;
    private long timerStart = 0, finishedElapsed = -1;
    private final Runnable timerTick = new Runnable() {
        @Override public void run() {
            if (destroyed || editing) return;
            updateTimer();
            if (finishedElapsed < 0) timerText.postDelayed(this, 250);
        }
    };
    private final ExecutorService solverExecutor = Executors.newSingleThreadExecutor();
    private Future<?> pendingCheck;
    private Runnable scheduledCheck;
    private int[] lastCheckedBoard;
    private int checkVersion;
    private boolean destroyed;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        // Keep controls clear of the status and navigation bars.
        View root = findViewById(R.id.main);
        root.setHapticFeedbackEnabled(false);
        getWindow().getDecorView().setHapticFeedbackEnabled(false);
        getWindow().setStatusBarColor(BACKGROUND);
        getWindow().setNavigationBarColor(BACKGROUND);
        if (android.os.Build.VERSION.SDK_INT >= 26) {
            getWindow().getDecorView().setSystemUiVisibility(
                    0);
        }
        if (android.os.Build.VERSION.SDK_INT >= 30) {
            getWindow().setDecorFitsSystemWindows(false);
            root.setOnApplyWindowInsetsListener((view, insets) -> {
                android.graphics.Insets bars = insets.getInsets(
                        WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout());
                view.setPadding(bars.left, bars.top, bars.right, bars.bottom);
                return WindowInsets.CONSUMED;
            });
            root.requestApplyInsets();
        } else {
            root.setFitsSystemWindows(true);
        }

        puzzleStatus = findViewById(R.id.puzzleStatus);
        notesButton = findViewById(R.id.notesButton);
        timerText = findViewById(R.id.timerText);
        undoButton = findViewById(R.id.undoButton);
        colorButton = findViewById(R.id.colorButton);
        primaryAction = findViewById(R.id.primaryAction);
        backButton = findViewById(R.id.backButton);

        FrameLayout boardHost = findViewById(R.id.sudokuBoard);
        boardView = new BoardView();
        boardHost.addView(boardView, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        createNumberPad();
        backButton.setBackground(null);
        styleButton(primaryAction, BLUE, ON_BLUE, Color.TRANSPARENT, 12);

        notesButton.setOnClickListener(v -> {
            tool = !colorMode && tool == Tool.NOTES ? Tool.NUMBER : Tool.NOTES;
            colorMode = false;
            render();
        });
        colorButton.setOnClickListener(v -> {
            colorMode = !colorMode;
            tool = Tool.NUMBER;
            render();
        });
        undoButton.setOnClickListener(v -> undo());
        primaryAction.setOnClickListener(v -> {
            if (editing) startPlaying();
        });
        backButton.setOnClickListener(v -> {
            if (!editing) returnToEditor();
        });

        // Disable click sounds, vibrations and default press animations on every view.
        disableTouchFeedback(getWindow().getDecorView());

        if (savedInstanceState != null) restoreState(savedInstanceState);
        render();
        if (!editing) timerTick.run();
    }

    private void createNumberPad() {
        LinearLayout pad = findViewById(R.id.numberPad);
        for (int row = 0; row < 2; row++) {
            LinearLayout line = new LinearLayout(this);
            line.setOrientation(LinearLayout.HORIZONTAL);
            line.setGravity(android.view.Gravity.CENTER);
            pad.addView(line, new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
            for (int col = 0; col < 5; col++) {
                final int digit = row * 5 + col + 1;
                PadKey key = new PadKey(digit);
                LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
                        0, ViewGroup.LayoutParams.MATCH_PARENT, 1f);
                line.addView(key, params);
                if (digit <= SIZE) numberButtons[digit - 1] = key;
                else eraseKey = key;
                key.setOnClickListener(v -> {
                    if (digit == 10) {
                        tool = tool == Tool.ERASE ? Tool.NUMBER : Tool.ERASE;
                    } else {
                        if (colorMode) selectedColor = tool != Tool.ERASE && selectedColor == digit ? 0 : digit;
                        else selectedNumber = tool != Tool.ERASE && selectedNumber == digit ? 0 : digit;
                        if (tool == Tool.ERASE) tool = Tool.NUMBER;
                    }
                    render();
                });
            }
        }
    }

    private int remaining(int digit) {
        int count = 9;
        for (int value : board) if (value == digit) count--;
        return Math.max(0, count);
    }

    // Circular keys with a large digit and a smaller remaining count.
    private class PadKey extends View {
        private final int digit;
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        PadKey(int digit) {
            super(MainActivity.this);
            this.digit = digit;
            setForeground(null);
            setClickable(true);
            setFocusable(true);
            setHapticFeedbackEnabled(false);
        }
        @Override protected void onMeasure(int widthSpec, int heightSpec) {
            int width = MeasureSpec.getSize(widthSpec);
            setMeasuredDimension(width, resolveSize(width, heightSpec));
        }
        void refresh() {
            boolean active = digit == 10 ? tool == Tool.ERASE :
                    colorMode ? colorSelected(digit) : numberSelected(digit);
            setSelected(active);
            setContentDescription(digit == 10 ? "Erase" : colorMode ? COLOR_NAMES[digit - 1]
                    : "Number " + digit + ", " + remaining(digit) + " remaining");
            invalidate();
        }
        @Override protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            float x = getWidth() / 2f, y = getHeight() / 2f;
            float r = Math.max(0, Math.min(x, y) * 0.87f);
            boolean active = isSelected();
            paint.setStyle(Paint.Style.FILL);
            if (colorMode && digit <= 9) paint.setColor(active ? ACTIVE_COLORS[digit - 1] : MARK_COLORS[digit - 1]);
            else paint.setColor(active ? BLUE : BACKGROUND);
            canvas.drawCircle(x, y, r, paint);
            paint.setStyle(Paint.Style.STROKE);
            paint.setStrokeWidth(dp(1));
            paint.setColor(active ? BLUE : PAD_BORDER);
            canvas.drawCircle(x, y, r, paint);
            paint.setStyle(Paint.Style.FILL);
            if (colorMode && digit <= 9) return;
            paint.setColor(active ? ON_BLUE : INK);
            paint.setTypeface(Typeface.create("sans-serif", Typeface.BOLD));
            paint.setTextSize(r * 1.12f);
            drawKeyText(canvas, digit == 10 ? "X" : String.valueOf(digit), x,
                    digit == 10 ? y : y - r * .10f);
            if (digit <= 9) {
                paint.setTypeface(Typeface.create("sans-serif", Typeface.NORMAL));
                paint.setTextSize(r * .40f);
                paint.setColor(active ? ON_BLUE : INK);
                drawKeyText(canvas, String.valueOf(remaining(digit)), x, y + r * .70f);
            }
        }
        private void drawKeyText(Canvas canvas, String text, float x, float y) {
            paint.setTextAlign(Paint.Align.CENTER);
            Paint.FontMetrics fm = paint.getFontMetrics();
            canvas.drawText(text, x, y - (fm.ascent + fm.descent) / 2, paint);
        }
    }

    private void onCellPressed(int index) {

        // Color annotations are independent of digits and can also mark clues.
        if (colorMode) {
            int next = tool == Tool.ERASE ? 0 : toggleMark(marks[index], selectedColor);
            if (next != marks[index]) {
                pushUndo();
                marks[index] = next;
                render();
            }
            return;
        }
        if (tool != Tool.ERASE && selectedNumber == 0) return;

        // In play mode, the original clues cannot be changed.
        if (!editing && givens[index] != 0) {
            return;
        }

        if (tool == Tool.ERASE) {
            if (board[index] != 0 || notes[index] != 0) {
                pushUndo();
                board[index] = 0;
                notes[index] = 0;
            }
        } else if (tool == Tool.NOTES) {
            // Toggle the selected pencil mark in an empty cell.
            if (board[index] == 0) {
                pushUndo();
                notes[index] ^= 1 << (selectedNumber - 1);
            }
        } else {
            // Tap the selected digit again to remove it.
            // Selecting a different digit replaces the current value.
            pushUndo();
            board[index] = board[index] == selectedNumber ? 0 : selectedNumber;
            notes[index] = 0;
        }

        render();
    }

    // Add or remove a color. A third color replaces the oldest one.
    private static int toggleMark(int packed, int color) {
        if (color == 0) return packed;
        int first = packed & 15;
        int second = (packed >>> 4) & 15;
        if (first == color) return second;
        if (second == color) return first;
        if (first == 0) return color;
        if (second == 0) return first | (color << 4);
        return second | (color << 4);
    }

    private boolean numberSelected(int number) {
        return !colorMode && tool != Tool.ERASE && selectedNumber != 0
                && selectedNumber == number;
    }

    private boolean colorSelected(int color) {
        return colorMode && tool != Tool.ERASE && selectedColor != 0
                && selectedColor == color;
    }

    private int markColor(int color) {
        return colorSelected(color) ? ACTIVE_COLORS[color - 1] : MARK_COLORS[color - 1];
    }

    private void pushUndo() {
        if (undoHistory.size() >= MAX_UNDO) undoHistory.removeFirst();
        undoHistory.addLast(new Snapshot(board.clone(), notes.clone(), marks.clone()));
    }

    private void undo() {
        if (undoHistory.isEmpty()) return;
        Snapshot previous = undoHistory.removeLast();
        board = previous.board;
        notes = previous.notes;
        marks = previous.marks;
        render();
    }

    private static class Snapshot {
        final int[] board, notes, marks;
        Snapshot(int[] board, int[] notes, int[] marks) {
            this.board = board;
            this.notes = notes;
            this.marks = marks;
        }
    }

    // Accept any custom board, without checking uniqueness or solvability.
    private void startPlaying() {
        givens = board.clone();
        editorNotes = notes.clone();
        editorMarks = marks.clone();
        editing = false;
        timerStart = SystemClock.elapsedRealtime();
        finishedElapsed = -1;
        timerText.removeCallbacks(timerTick);
        colorMode = false;
        tool = Tool.NUMBER;
        undoHistory.clear();
        render();
        timerTick.run();
    }

    // Restore the original custom puzzle, not the moves made during play.
    private void returnToEditor() {
        board = givens.clone();
        notes = editorNotes.clone();
        marks = editorMarks.clone();
        editing = true;
        timerText.removeCallbacks(timerTick);
        timerStart = 0;
        finishedElapsed = -1;
        colorMode = false;
        tool = Tool.NUMBER;
        undoHistory.clear();
        render();
    }

    private int countFilled(int[] values) {
        int count = 0;
        for (int value : values) if (value != 0) count++;
        return count;
    }

    private void findConflicts() {
        Arrays.fill(conflicts, false);
        for (int a = 0; a < CELLS; a++) {
            if (board[a] == 0) continue;
            for (int b = a + 1; b < CELLS; b++) {
                if (board[a] != board[b]) continue;
                if (a / SIZE == b / SIZE || a % SIZE == b % SIZE || boxOf(a) == boxOf(b)) {
                    conflicts[a] = true;
                    conflicts[b] = true;
                }
            }
        }
    }

    private boolean containsConflict() {
        for (boolean value : conflicts) if (value) return true;
        return false;
    }

    private void render() {
        // Never reveal mistakes or conflicts while the player is solving.
        if (editing) findConflicts();
        else Arrays.fill(conflicts, false);

        for (PadKey key : numberButtons) key.refresh();
        eraseKey.refresh();
        undoButton.setEnabled(!undoHistory.isEmpty());
        styleTool(colorButton, colorMode);
        styleTool(notesButton, !colorMode && tool == Tool.NOTES);
        styleTool(undoButton, false);

        primaryAction.setText("Create");
        primaryAction.setVisibility(editing ? View.VISIBLE : View.GONE);
        primaryAction.setEnabled(editing);

        backButton.setVisibility(editing ? View.GONE : View.VISIBLE);
        puzzleStatus.setVisibility(editing ? View.VISIBLE : View.GONE);
        timerText.setVisibility(editing ? View.GONE : View.VISIBLE);
        if (!editing) {
            boolean solved = countFilled(board) == CELLS && checkPuzzle(board).count == 1;
            if (solved && finishedElapsed < 0) finishedElapsed = SystemClock.elapsedRealtime() - timerStart;
            else if (!solved && finishedElapsed >= 0) {
                timerStart = SystemClock.elapsedRealtime() - finishedElapsed;
                finishedElapsed = -1;
                timerText.removeCallbacks(timerTick);
                timerTick.run();
            }
            updateTimer();
        }

        boardView.refreshCells();
        if (editing) updatePuzzleStatus();
        else if (lastCheckedBoard != null) cancelPuzzleCheck();
    }

    private void updateTimer() {
        long elapsed = finishedElapsed >= 0 ? finishedElapsed : SystemClock.elapsedRealtime() - timerStart;
        long seconds = Math.max(0, elapsed / 1000);
        String text = seconds < 60 ? seconds + "S" : seconds < 3600
                ? String.format(Locale.US, "%dM %02dS", seconds / 60, seconds % 60)
                : String.format(Locale.US, "%dH %02dM %02dS", seconds / 3600, (seconds / 60) % 60, seconds % 60);
        timerText.setText(text);
    }

    private void styleTool(ImageButton button, boolean active) {
        if (!(button.getBackground() instanceof StateListDrawable)) {
            StateListDrawable states = new StateListDrawable();
            states.addState(new int[] {android.R.attr.state_selected},
                    new InsetDrawable(rounded(BLUE, Color.TRANSPARENT, 24), dp(12), 0, dp(12), 0));
            states.addState(new int[0], rounded(BACKGROUND, Color.TRANSPARENT, 24));
            states.setEnterFadeDuration(0);
            states.setExitFadeDuration(0);
            button.setBackground(states);
            button.setPadding(0, 0, 0, 0);
        }
        button.setSelected(active);
        button.setColorFilter(active ? ON_BLUE : INK);
        button.setHapticFeedbackEnabled(false);
        button.setAlpha(button.isEnabled() ? 1f : 0.42f);
    }

    private void styleButton(Button button, int fill, int text, int stroke, int radius) {
        button.setHapticFeedbackEnabled(false);
        button.setAllCaps(false);
        button.setTextColor(text);
        button.setTextSize(13);
        button.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        button.setMinWidth(0);
        button.setMinimumWidth(0);
        button.setMinHeight(0);
        button.setMinimumHeight(0);
        button.setPadding(dp(2), 0, dp(2), 0);
        button.setSingleLine(true);
        button.setStateListAnimator(null);
        button.setBackgroundTintList(null);
        button.setBackground(rounded(fill, stroke, radius));
    }

    // Disable Android's built-in click sounds and touch feedback throughout the app.
    private void disableTouchFeedback(View view) {
        view.setSoundEffectsEnabled(false);
        view.setHapticFeedbackEnabled(false);
        view.setStateListAnimator(null);
        if (view instanceof ViewGroup) {
            ViewGroup group = (ViewGroup) view;
            for (int i = 0; i < group.getChildCount(); i++) {
                disableTouchFeedback(group.getChildAt(i));
            }
        }
    }

    private GradientDrawable rounded(int fill, int stroke, int radius) {
        GradientDrawable drawable = new GradientDrawable();
        drawable.setColor(fill);
        drawable.setCornerRadius(dp(radius));
        if (stroke != Color.TRANSPARENT) drawable.setStroke(dp(1), stroke);
        return drawable;
    }

    private int dp(float value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    // Portrait proportions measured from the S20 FE reference screenshot.
    // Coordinates use the usable screen (excluding system bars), not raw pixels.
    public static class ReferenceLayout extends FrameLayout {
        private final int[] tops = new int[4];
        private final int[] widths = new int[4];
        private final int[] heights = new int[4];

        public ReferenceLayout(Context context, AttributeSet attrs) {
            super(context, attrs);
        }

        @Override protected void onMeasure(int widthSpec, int heightSpec) {
            int width = MeasureSpec.getSize(widthSpec);
            int height = MeasureSpec.getSize(heightSpec);
            int w = Math.max(0, width - getPaddingLeft() - getPaddingRight());
            int h = Math.max(0, height - getPaddingTop() - getPaddingBottom());

            // Scale the board and keypad together if display zoom makes the window shorter.
            int unit = Math.min(w, Math.round(h / 1.75f));
            widths[0] = Math.round(w * .94f);
            heights[0] = Math.min(Math.round(w * .15f), Math.round(h * .09f));
            tops[0] = Math.max(0, Math.round(h * .034f - heights[0] / 2f));

            widths[1] = Math.round(unit * .987f);
            heights[1] = widths[1];
            widths[2] = Math.round(unit * .825f);
            heights[2] = Math.round(unit * .33f);
            widths[3] = Math.round(unit * .82f);
            heights[3] = Math.round(unit * .086f);

            int gap = Math.round(unit * .018f);
            tops[3] = Math.max(0, Math.min(h - heights[3],
                    Math.round(h * .958f - heights[3] / 2f)));
            tops[2] = Math.min(Math.round(h * .699f), tops[3] - heights[2] - gap);
            tops[1] = Math.min(Math.round(h * .134f), tops[2] - heights[1] - gap);
            tops[1] = Math.max(tops[0] + heights[0] + gap, tops[1]);
            tops[2] = Math.max(tops[1] + heights[1] + gap, tops[2]);

            int[] ids = {R.id.header, R.id.sudokuBoard, R.id.numberPad, R.id.toolBar};
            for (int i = 0; i < ids.length; i++) {
                View child = findViewById(ids[i]);
                child.measure(MeasureSpec.makeMeasureSpec(widths[i], MeasureSpec.EXACTLY),
                        MeasureSpec.makeMeasureSpec(heights[i], MeasureSpec.EXACTLY));
            }
            setMeasuredDimension(width, height);
        }

        @Override protected void onLayout(boolean changed, int l, int t, int r, int b) {
            int w = getWidth() - getPaddingLeft() - getPaddingRight();
            int[] ids = {R.id.header, R.id.sudokuBoard, R.id.numberPad, R.id.toolBar};
            for (int i = 0; i < ids.length; i++) {
                int x = getPaddingLeft() + (w - widths[i]) / 2;
                int y = getPaddingTop() + tops[i];
                findViewById(ids[i]).layout(x, y, x + widths[i], y + heights[i]);
            }
        }
    }

    // Responsive board with 81 accessible, individually tappable cell views.
    private class BoardView extends ViewGroup {
        private final CellView[] cells = new CellView[CELLS];
        private final Paint gridPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private int side, left;

        BoardView() {
            super(MainActivity.this);
            setClipChildren(false);
            setClipToPadding(false);
            for (int i = 0; i < CELLS; i++) {
                cells[i] = new CellView(i);
                addView(cells[i]);
            }
        }

        @Override
        protected void onMeasure(int widthSpec, int heightSpec) {
            int width = MeasureSpec.getSize(widthSpec);
            if (MeasureSpec.getMode(widthSpec) == MeasureSpec.UNSPECIFIED) width = dp(340);
            side = width;
            if (MeasureSpec.getMode(heightSpec) != MeasureSpec.UNSPECIFIED) {
                side = Math.min(side, MeasureSpec.getSize(heightSpec));
            }
            side = Math.max(0, side);
            setMeasuredDimension(resolveSize(width, widthSpec), resolveSize(side, heightSpec));
            for (int i = 0; i < CELLS; i++) {
                int row = i / SIZE, col = i % SIZE;
                int cellWidth = (col + 1) * side / SIZE - col * side / SIZE;
                int cellHeight = (row + 1) * side / SIZE - row * side / SIZE;
                cells[i].measure(MeasureSpec.makeMeasureSpec(cellWidth, MeasureSpec.EXACTLY),
                        MeasureSpec.makeMeasureSpec(cellHeight, MeasureSpec.EXACTLY));
            }
        }

        @Override
        protected void onLayout(boolean changed, int l, int t, int r, int b) {
            left = (getWidth() - side) / 2;
            for (int i = 0; i < CELLS; i++) {
                int row = i / SIZE, col = i % SIZE;
                cells[i].layout(left + col * side / SIZE, row * side / SIZE,
                        left + (col + 1) * side / SIZE, (row + 1) * side / SIZE);
            }
        }

        @Override
        protected void dispatchDraw(Canvas canvas) {
            super.dispatchDraw(canvas);
            if (side == 0) return;
            // Draw the reference-style grid last, above every cell background and highlight.
            gridPaint.setStyle(Paint.Style.STROKE);
            float cell = side / 9f;

            // Short thin subdivision segments inside each cell, with small gaps at intersections.
            gridPaint.setColor(BORDER);
            gridPaint.setStrokeWidth(cell / 36f);
            gridPaint.setStrokeCap(Paint.Cap.ROUND);
            float inset = cell * (7f / 36f);
            for (int i = 1; i < SIZE; i++) {
                if (i % 3 == 0) continue;
                float p = i * cell;
                for (int row = 0; row < SIZE; row++) {
                    float y0 = row * cell;
                    float y1 = y0 + cell;
                    canvas.drawLine(left + p, y0 + inset, left + p, y1 - inset, gridPaint);
                }
                for (int col = 0; col < SIZE; col++) {
                    float x0 = left + col * cell;
                    float x1 = x0 + cell;
                    canvas.drawLine(x0 + inset, p, x1 - inset, p, gridPaint);
                }
            }

            // Strong blue 3x3 lines spanning the board.
            gridPaint.setColor(GRID_OUTLINE);
            gridPaint.setStrokeWidth(cell * (1.7f / 36f));
            gridPaint.setStrokeCap(Paint.Cap.ROUND);
            float end = cell / 36f;
            for (int i = 3; i < SIZE; i += 3) {
                float p = i * cell;
                canvas.drawLine(left + p, end, left + p, side - end, gridPaint);
                canvas.drawLine(left + end, p, left + side - end, p, gridPaint);
            }
            gridPaint.setStyle(Paint.Style.FILL);
        }

        void refreshCells() {
            for (CellView cell : cells) {
                cell.refreshDescription();
                cell.invalidate();
            }
            invalidate();
        }
    }

    private class CellView extends View {
        private final int index;
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path triangle = new Path();
        private final Typeface digitTypeface = numberTypeface();
        private final Typeface noteTypeface = Typeface.create("sans-serif-medium", Typeface.NORMAL);

        CellView(int index) {
            super(MainActivity.this);
            this.index = index;
            setHapticFeedbackEnabled(false);
            setClickable(true);
            setFocusable(true);
            setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_YES);
            setOnClickListener(v -> onCellPressed(index));
        }

        void refreshDescription() {
            StringBuilder description = new StringBuilder("Row ")
                    .append(index / SIZE + 1).append(", column ").append(index % SIZE + 1);
            if (board[index] != 0) description.append(", number ").append(board[index]);
            else {
                description.append(", empty");
                if (notes[index] != 0) {
                    description.append(", notes");
                    for (int n = 1; n <= SIZE; n++) {
                        if ((notes[index] & (1 << (n - 1))) != 0) description.append(" ").append(n);
                    }
                }
            }
            if (!editing && givens[index] != 0) description.append(", starting clue");
            if (editing && conflicts[index]) description.append(", conflict");
            if (numberSelected(board[index]) || (!colorMode && tool != Tool.ERASE
                    && selectedNumber != 0 && (notes[index] & (1 << (selectedNumber - 1))) != 0)) {
                description.append(", matches selected number");
            }
            int first = marks[index] & 15, second = (marks[index] >>> 4) & 15;
            if (first != 0) description.append(", ").append(COLOR_NAMES[first - 1]).append(" highlight");
            if (second != 0) description.append(", ").append(COLOR_NAMES[second - 1]).append(" highlight");
            setContentDescription(description.toString());
            setEnabled(true);
        }

        @Override
        protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            float w = getWidth(), h = getHeight();
            float size = Math.min(w, h);
            int value = board[index];
            boolean clue = editing ? value != 0 : givens[index] != 0;
            boolean conflict = editing && conflicts[index];
            boolean matches = numberSelected(value);
            int first = marks[index] & 15, second = (marks[index] >>> 4) & 15;
            boolean marked = first != 0;

            // Neutral cell background; selection highlights are circles behind the text.
            int fill = conflict ? RED_LIGHT : (clue ? CLUE_BG : SURFACE);
            paint.setColor(fill);
            canvas.drawRect(0, 0, w, h, paint);

            // Draw annotations below digits and notes, and below the board grid.
            if (marked) {
                paint.setColor(markColor(first));
                canvas.drawRect(0, 0, w, h, paint);
                if (second != 0) {
                    // Top-left to bottom-right diagonal: two equal triangles.
                    triangle.reset();
                    triangle.moveTo(0, 0);
                    triangle.lineTo(w, h);
                    triangle.lineTo(0, h);
                    triangle.close();
                    paint.setColor(markColor(second));
                    canvas.drawPath(triangle, paint);
                }
                // Only editor conflicts need an outline on top of a manual color annotation.
                if (conflict) {
                    paint.setStyle(Paint.Style.STROKE);
                    paint.setStrokeWidth(dp(2));
                    paint.setColor(RED);
                    float inset = dp(2);
                    canvas.drawRect(inset, inset, w - inset, h - inset, paint);
                    paint.setStyle(Paint.Style.FILL);
                }
            }

            // Match the circular selection marker in the reference. Keep annotation corners visible.
            if (matches) {
                paint.setColor(BLUE);
                canvas.drawCircle(w / 2f, h / 2f, size * 0.43f, paint);
            }

            if (value != 0) {
                paint.setTypeface(digitTypeface);
                paint.setTextSize(size * (21f / 36f));
                paint.setColor(matches ? ON_BLUE : INK);
                drawCenteredText(canvas, String.valueOf(value), w / 2, h / 2);
            } else if (notes[index] != 0) {
                float stepX = w / 3, stepY = h / 3;
                for (int n = 1; n <= SIZE; n++) {
                    if ((notes[index] & (1 << (n - 1))) == 0) continue;
                    float cx = ((n - 1) % 3 + 0.5f) * stepX;
                    float cy = ((n - 1) / 3 + 0.5f) * stepY;
                    boolean active = numberSelected(n);
                    if (active) {
                        paint.setColor(BLUE);
                        float radius = Math.min(stepX, stepY) * 0.44f;
                        canvas.drawCircle(cx, cy, radius, paint);
                    }
                    paint.setColor(active ? ON_BLUE : INK);
                    paint.setTypeface(noteTypeface);
                    paint.setTextSize(size * 0.23f);
                    drawCenteredText(canvas, String.valueOf(n), cx, cy);
                }
            }

        }

        private void drawCenteredText(Canvas canvas, String text, float x, float y) {
            paint.setTextAlign(Paint.Align.CENTER);
            Paint.FontMetrics fm = paint.getFontMetrics();
            canvas.drawText(text, x, y - (fm.ascent + fm.descent) / 2, paint);
        }
    }

    private static int boxOf(int index) {
        return (index / 27) * 3 + (index % SIZE) / 3;
    }

    // Cancel editor-only validation when entering play mode.
    private void cancelPuzzleCheck() {
        checkVersion++;
        lastCheckedBoard = null;
        if (scheduledCheck != null) puzzleStatus.removeCallbacks(scheduledCheck);
        if (pendingCheck != null) pendingCheck.cancel(true);
        scheduledCheck = null;
        pendingCheck = null;
    }

    // Check the current board only when its numbers change (not notes or selection).
    private void updatePuzzleStatus() {
        if (!editing || Arrays.equals(lastCheckedBoard, board)) return;
        lastCheckedBoard = board.clone();
        int version = ++checkVersion;
        if (scheduledCheck != null) puzzleStatus.removeCallbacks(scheduledCheck);
        if (pendingCheck != null) pendingCheck.cancel(true);

        if (containsConflict()) {
            showPuzzleStatus("✕  Conflicting numbers", RED, RED_LIGHT);
            return;
        }
        if (countFilled(board) == CELLS) {
            showPuzzleStatus("✓  Correct • Solved", GREEN, GREEN_DARK);
            return;
        }
        // A blank board has many solutions; no search is needed.
        if (countFilled(board) == 0) {
            showPuzzleStatus("✕  Multiple solutions", RED, RED_LIGHT);
            return;
        }

        showPuzzleStatus("Checking…", MUTED, SURFACE);
        int[] snapshot = board.clone();
        // Debounce rapid edits and run the uniqueness check off the UI thread.
        scheduledCheck = () -> {
            if (destroyed || !editing || version != checkVersion) return;
            pendingCheck = solverExecutor.submit(() -> {
                PuzzleCheck result = checkPuzzle(snapshot);
                if (Thread.currentThread().isInterrupted()) return;
                runOnUiThread(() -> {
                    // Ignore stale results if the board changed during the search.
                    if (destroyed || !editing || version != checkVersion) return;
                    if (result.count == 0) {
                        showPuzzleStatus("✕  No solution", RED, RED_LIGHT);
                    } else if (result.count == 1) {
                        showPuzzleStatus("✓  Unique solution", GREEN, GREEN_DARK);
                    } else {
                        showPuzzleStatus("✕  Multiple solutions", RED, RED_LIGHT);
                    }
                });
            });
        };
        puzzleStatus.postDelayed(scheduledCheck, 180);
    }

    private void showPuzzleStatus(String text, int foreground, int background) {
        puzzleStatus.setText(text);
        puzzleStatus.setTextColor(foreground);
        puzzleStatus.setBackground(rounded(background, Color.TRANSPARENT, 16));
    }

    @Override
    protected void onDestroy() {
        destroyed = true;
        if (timerText != null) timerText.removeCallbacks(timerTick);
        checkVersion++;
        if (scheduledCheck != null && puzzleStatus != null) {
            puzzleStatus.removeCallbacks(scheduledCheck);
        }
        if (pendingCheck != null) pendingCheck.cancel(true);
        solverExecutor.shutdownNow();
        super.onDestroy();
    }

    private static class PuzzleCheck {
        int count;
    }

    private static PuzzleCheck checkPuzzle(int[] puzzle) {
        PuzzleCheck result = new PuzzleCheck();
        int[] work = puzzle.clone();
        int[] rows = new int[SIZE], cols = new int[SIZE], boxes = new int[SIZE];
        for (int i = 0; i < CELLS; i++) {
            int value = work[i];
            if (value == 0) continue;
            if (value < 1 || value > SIZE) return result;
            int r = i / SIZE, c = i % SIZE, b = boxOf(i);
            int bit = 1 << (value - 1);
            if (((rows[r] | cols[c] | boxes[b]) & bit) != 0) return result;
            rows[r] |= bit;
            cols[c] |= bit;
            boxes[b] |= bit;
        }
        search(work, rows, cols, boxes, result);
        return result;
    }

    private static void search(int[] work, int[] rows, int[] cols, int[] boxes, PuzzleCheck result) {
        if (result.count >= 2 || Thread.currentThread().isInterrupted()) return;
        int best = -1, bestMask = 0, bestCount = 10;

        // Pick the empty cell with the fewest legal candidates.
        for (int i = 0; i < CELLS; i++) {
            if (work[i] != 0) continue;
            int r = i / SIZE, c = i % SIZE, b = boxOf(i);
            int mask = FULL_MASK & ~(rows[r] | cols[c] | boxes[b]);
            int count = Integer.bitCount(mask);
            if (count == 0) return;
            if (count < bestCount) {
                best = i;
                bestMask = mask;
                bestCount = count;
                if (count == 1) break;
            }
        }

        if (best == -1) {
            result.count++;
            return;
        }

        int r = best / SIZE, c = best % SIZE, b = boxOf(best);
        while (bestMask != 0 && result.count < 2 && !Thread.currentThread().isInterrupted()) {
            int bit = bestMask & -bestMask;
            bestMask ^= bit;
            work[best] = Integer.numberOfTrailingZeros(bit) + 1;
            rows[r] |= bit;
            cols[c] |= bit;
            boxes[b] |= bit;
            search(work, rows, cols, boxes, result);
            work[best] = 0;
            rows[r] ^= bit;
            cols[c] ^= bit;
            boxes[b] ^= bit;
        }
    }

    @Override
    protected void onSaveInstanceState(Bundle outState) {
        outState.putIntArray("board", board);
        outState.putIntArray("givens", givens);
        outState.putIntArray("editorNotes", editorNotes);
        outState.putIntArray("notes", notes);
        outState.putIntArray("marks", marks);
        outState.putIntArray("editorMarks", editorMarks);
        outState.putBoolean("colorMode", colorMode);
        outState.putInt("selectedColor", selectedColor);
        outState.putBoolean("editing", editing);
        outState.putLong("timerStart", timerStart);
        outState.putLong("finishedElapsed", finishedElapsed);
        outState.putInt("selectedNumber", selectedNumber);
        outState.putString("tool", tool.name());
        // Preserve undo history across screen rotations.
        int[] history = new int[undoHistory.size() * CELLS * 3];
        int offset = 0;
        for (Snapshot snapshot : undoHistory) {
            System.arraycopy(snapshot.board, 0, history, offset, CELLS);
            System.arraycopy(snapshot.notes, 0, history, offset + CELLS, CELLS);
            System.arraycopy(snapshot.marks, 0, history, offset + CELLS * 2, CELLS);
            offset += CELLS * 3;
        }
        outState.putIntArray("historyWithMarks", history);
        super.onSaveInstanceState(outState);
    }

    private void restoreState(Bundle state) {
        int[] savedBoard = state.getIntArray("board");
        int[] savedGivens = state.getIntArray("givens");
        int[] savedNotes = state.getIntArray("notes");
        int[] savedEditorNotes = state.getIntArray("editorNotes");
        if (savedBoard != null && savedBoard.length == CELLS) board = savedBoard;
        if (savedGivens != null && savedGivens.length == CELLS) givens = savedGivens;
        if (savedNotes != null && savedNotes.length == CELLS) notes = savedNotes;
        if (savedEditorNotes != null && savedEditorNotes.length == CELLS) editorNotes = savedEditorNotes;
        int[] savedMarks = state.getIntArray("marks");
        int[] savedEditorMarks = state.getIntArray("editorMarks");
        if (savedMarks != null && savedMarks.length == CELLS) marks = savedMarks;
        if (savedEditorMarks != null && savedEditorMarks.length == CELLS) editorMarks = savedEditorMarks;
        colorMode = state.getBoolean("colorMode", false);
        selectedColor = state.getInt("selectedColor", 0);
        editing = state.getBoolean("editing", true);
        timerStart = state.getLong("timerStart", SystemClock.elapsedRealtime());
        finishedElapsed = state.getLong("finishedElapsed", -1);
        selectedNumber = state.getInt("selectedNumber", 1);
        tool = Tool.valueOf(state.getString("tool", Tool.NUMBER.name()));
        int[] history = state.getIntArray("historyWithMarks");
        if (history != null) {
            for (int i = 0; i + CELLS * 3 <= history.length; i += CELLS * 3) {
                undoHistory.addLast(new Snapshot(Arrays.copyOfRange(history, i, i + CELLS),
                        Arrays.copyOfRange(history, i + CELLS, i + CELLS * 2),
                        Arrays.copyOfRange(history, i + CELLS * 2, i + CELLS * 3)));
            }
        } else {
            // Restore older saved states that did not include color annotations.
            history = state.getIntArray("history");
            if (history != null) {
                for (int i = 0; i + CELLS * 2 <= history.length; i += CELLS * 2) {
                    undoHistory.addLast(new Snapshot(Arrays.copyOfRange(history, i, i + CELLS),
                            Arrays.copyOfRange(history, i + CELLS, i + CELLS * 2), new int[CELLS]));
                }
            }
        }
    }

}
