#pragma once
#include <bitset>
#include "raylib.h"

// === 棋盘参数 ===
constexpr int   BOARD_SIZE = 15;                       // 15 路棋盘
constexpr float CELL_SIZE  = 60.0f;                    // 每格像素
constexpr float MARGIN     = 40.0f;                    // 边线到窗口边缘的留白

constexpr int   WINDOW_W = (int)(CELL_SIZE * (BOARD_SIZE - 1) + MARGIN * 2);
constexpr int   WINDOW_H = WINDOW_W;

// 棋盘第一条线（左上角交点）在屏幕中的位置
constexpr float ORIGIN_X = MARGIN;
constexpr float ORIGIN_Y = MARGIN;

// 窗口背景（main 里清屏也要用，所以放在头文件里声明）
extern const Color COLOR_WINDOW;

// (row, col) 是 0..BOARD_SIZE-1 的棋盘交点索引，返回屏幕像素坐标
Vector2 BoardToScreen(int row, int col);

// 绘制整个棋盘（含黑白棋子）
void GUI_init_board(std::bitset<256>* bb, std::bitset<256>* wb);
