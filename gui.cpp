#include "gui.h"
using namespace std;

// 颜色
const Color COLOR_BG      = { 222, 184, 135, 255 };    // 木色棋盘
const Color COLOR_LINE    = {  80,  50,  20, 255 };    // 线条 / 星位
const Color COLOR_WHITE   = { 255, 255, 255, 255 };    // 棋子白色
const Color COLOR_BLACK   = {   0,   0,   0, 255 };    // 棋子黑色
const Color COLOR_BORDER  = { 120,  80,  40, 255 };    // 外框
const Color COLOR_WINDOW  = { 245, 222, 179, 255 };    // 窗口背景

// ==== 坐标转换 ===
// (row, col) 是 0..BOARD_SIZE-1 的棋盘交点索引，返回屏幕像素坐标
Vector2 BoardToScreen(int row, int col) {
	return Vector2{ ORIGIN_X + col * CELL_SIZE,
	ORIGIN_Y + row * CELL_SIZE };
}

// === 绘制棋盘 ===
void GUI_init_board(bitset<256>* bb,bitset<256>* wb) {
	const float gridPx = CELL_SIZE * (BOARD_SIZE - 1);   // 网格总跨度
	
	// 1) 木质底板（比网格各向外扩半格）
	Rectangle boardRect{
		ORIGIN_X - CELL_SIZE * 0.5f,
		ORIGIN_Y - CELL_SIZE * 0.5f,
		gridPx + CELL_SIZE,
		gridPx + CELL_SIZE
	};
	DrawRectangleRec(boardRect, COLOR_BG);
	DrawRectangleLinesEx(boardRect, 2.0f, COLOR_BORDER);
	
	// 2) 横线与竖线
	for (int i = 0; i < BOARD_SIZE; ++i) {
		// 横线：第 i 行
		DrawLineEx(BoardToScreen(i, 0),
				   BoardToScreen(i, BOARD_SIZE - 1),
				   1.5f, COLOR_LINE);
		// 竖线：第 i 列
		DrawLineEx(BoardToScreen(0, i),
				   BoardToScreen(BOARD_SIZE - 1, i),
				   1.5f, COLOR_LINE);
	}
	
	// 3) 五个星位（四角 + 天元）
	const int stars[5][2] = { {3, 3}, {3, 11}, {11, 3}, {11, 11}, {7, 7} };
	for (const auto& s : stars) {
		DrawCircleV(BoardToScreen(s[0], s[1]), 4.0f, COLOR_LINE);
	}
	
	/// 渲染黑白棋
	for(int i = 0; i < 225; i++) {
		int x = i / 15; 
		int y = i % 15; 
		
		// 拿到棋子的中心坐标
		Vector2 pos = BoardToScreen(x, y);
		float radius = 25.0f; // 你的半径设定
		
		if ((*wb)[i]) {
			// 1. 画个稍微偏一点点灰的底色，自带一点边缘的立体感
			DrawCircleV(pos, radius, { 230, 230, 230, 255 }); 
			// 2. 内部画个纯白的小一点的圆，伪造陶瓷的边缘反光感
			DrawCircleV(pos, radius * 0.85f, WHITE);
			
			// 3. （可选）用细细的灰线描个边，防止白棋和浅色木纹混在一起
			// 注意：如果嫌 DrawCircleLines 太细，可以不用，或者用 DrawRing
			DrawCircleLines(pos.x, pos.y, radius, { 150, 150, 150, 255 }); 
		}
		
		if ((*bb)[i]) {
			// 1. 画深灰色的底色
			DrawCircleV(pos, radius, { 40, 40, 40, 255 }); 
			// 2. 内部画纯黑，制造一种微微的凹陷感（或者反过来，如果你想要凸起感，内部用深灰）
			DrawCircleV(pos, radius * 0.85f, BLACK);
		}
	}
}
