package com.example.sudoku;

import android.os.Bundle;
import android.widget.Button;
import android.graphics.Color;
import android.content.res.ColorStateList;
import androidx.appcompat.app.AppCompatActivity;

public class MainActivity extends AppCompatActivity {

    private boolean isRed = true;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        Button colorButton = findViewById(R.id.colorButton);

        colorButton.setOnClickListener(v -> {
            if (isRed) {
                colorButton.setBackgroundTintList(
                        ColorStateList.valueOf(Color.BLUE));
            } else {
                colorButton.setBackgroundTintList(
                        ColorStateList.valueOf(Color.RED));
            }

            isRed = !isRed;
        });
    }
}