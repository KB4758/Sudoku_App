package com.example.sudoku;

import android.os.Bundle;
import android.graphics.Color;
import android.view.Gravity;
import android.widget.GridLayout;
import android.widget.LinearLayout;
import android.widget.TextView;
import androidx.appcompat.app.AppCompatActivity;

public class MainActivity extends AppCompatActivity {

    private int[][] startingBoard;
    private int[][] currentBoard;

    private TextView[][] cells = new TextView[9][9];

    private int selectedRow = -1;
    private int selectedCol = -1;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        int[][] puzzle = {
                {5, 3, 0, 0, 7, 0, 0, 0, 0},
                {6, 0, 0, 1, 9, 5, 0, 0, 0},
                {0, 9, 8, 0, 0, 0, 0, 6, 0},
                {8, 0, 0, 0, 6, 0, 0, 0, 3},
                {4, 0, 0, 8, 0, 3, 0, 0, 1},
                {7, 0, 0, 0, 2, 0, 0, 0, 6},
                {0, 6, 0, 0, 0, 0, 2, 8, 0},
                {0, 0, 0, 4, 1, 9, 0, 0, 5},
                {0, 0, 0, 0, 8, 0, 0, 7, 9}
        };

        createGame(puzzle);
        createNumberPad();
    }

    private void createGame(int[][] startingArray) {

        startingBoard = new int[9][9];
        currentBoard = new int[9][9];

        // Copy the starting puzzle into both arrays
        for (int row = 0; row < 9; row++) {
            startingBoard[row] = startingArray[row].clone();
            currentBoard[row] = startingArray[row].clone();
        }

        selectedRow = -1;
        selectedCol = -1;

        GridLayout board = findViewById(R.id.sudokuBoard);
        board.removeAllViews();

        // Make the board square
        board.post(() -> {
            board.getLayoutParams().height = board.getWidth();
            board.requestLayout();
        });

        // Create the 81 cells
        for (int row = 0; row < 9; row++) {
            for (int col = 0; col < 9; col++) {

                TextView cell = new TextView(this);

                cell.setGravity(Gravity.CENTER);
                cell.setTextSize(24);
                cell.setTextColor(Color.BLACK);
                cell.setBackgroundColor(Color.WHITE);

                if (startingBoard[row][col] != 0) {
                    cell.setText(
                            String.valueOf(startingBoard[row][col])
                    );
                }

                GridLayout.LayoutParams params =
                        new GridLayout.LayoutParams(
                                GridLayout.spec(row, 1f),
                                GridLayout.spec(col, 1f)
                        );

                params.width = 0;
                params.height = 0;

                // Create thicker lines between 3x3 boxes
                int right = col == 8 ? 0 :
                        (col % 3 == 2 ? 3 : 1);

                int bottom = row == 8 ? 0 :
                        (row % 3 == 2 ? 3 : 1);

                params.setMargins(0, 0, dp(right), dp(bottom));
                cell.setLayoutParams(params);

                final int r = row;
                final int c = col;

                cell.setOnClickListener(v -> selectCell(r, c));

                cells[row][col] = cell;
                board.addView(cell);
            }
        }
    }

    private void createNumberPad() {

        LinearLayout numberPad = findViewById(R.id.numberPad);
        numberPad.removeAllViews();

        for (int i = 1; i <= 9; i++) {

            TextView number = new TextView(this);

            number.setText(String.valueOf(i));
            number.setTextSize(28);
            number.setTextColor(Color.parseColor("#2459A6"));
            number.setGravity(Gravity.CENTER);

            number.setLayoutParams(
                    new LinearLayout.LayoutParams(0, dp(60), 1f)
            );

            final int value = i;

            number.setOnClickListener(v -> enterNumber(value));

            numberPad.addView(number);
        }
    }

    private void selectCell(int row, int col) {

        // Remove previous highlight
        if (selectedRow != -1) {
            cells[selectedRow][selectedCol]
                    .setBackgroundColor(Color.WHITE);
        }

        selectedRow = row;
        selectedCol = col;

        cells[row][col].setBackgroundColor(
                Color.parseColor("#BBDEFB")
        );
    }

    private void enterNumber(int number) {

        // Check if a cell is selected
        if (selectedRow == -1) {
            return;
        }

        // Prevent changing original numbers
        if (startingBoard[selectedRow][selectedCol] != 0) {
            return;
        }

        // Update the actual array
        currentBoard[selectedRow][selectedCol] = number;

        // Update the visual board
        TextView cell = cells[selectedRow][selectedCol];

        cell.setText(String.valueOf(number));
        cell.setTextColor(Color.parseColor("#2459A6"));
    }

    private int dp(int value) {
        return Math.round(value *
                getResources().getDisplayMetrics().density);
    }
}