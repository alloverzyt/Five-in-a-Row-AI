#include<raylib.h>
#include "raylib.h"
#include "utils.h"
#include<bitset>
using namespace std;

// === 棋盘参数 ===
constexpr int   BOARD_SIZE = 15;                       // 15 路棋盘
constexpr float CELL_SIZE  = 60.0f;                    // 每格像素
constexpr float MARGIN     = 40.0f;                    // 边线到窗口边缘的留白

constexpr int   WINDOW_W = (int)(CELL_SIZE * (BOARD_SIZE - 1) + MARGIN * 2);
constexpr int   WINDOW_H = WINDOW_W;
const Color COLOR_WINDOW  = { 245, 222, 179, 255 };    // 窗口背景
//--------------------------------------
//棋盘存储，棋盘大小15*15=225
//黑棋
bitset<256> blackbit;
//白棋
bitset<256> whitebit;

//电脑是否先手
bool is_computer_first=0;

void GUI_init_board(bitset<256>* bb, bitset<256>* wb); // 绘图函数声明

void computer_cal();//电脑对战声明

void init_board(){
	blackbit.reset();
	whitebit.reset();
}

int main(){
	init_board();
	//初始化GUI棋盘
	SetConfigFlags(FLAG_MSAA_4X_HINT);                  // 抗锯齿，线更顺滑
	InitWindow(WINDOW_W, WINDOW_H, "Gomoku - raylib");
	SetTargetFPS(60);
	
	while (!WindowShouldClose()) {
		BeginDrawing();
		ClearBackground(COLOR_WINDOW);
		GUI_init_board(&blackbit,&whitebit);                          // 每帧绘制棋盘
		
		//检测鼠标点击
		EndDrawing();
		computer_cal();
	}
	CloseWindow();
	return 0;
}

