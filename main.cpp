#include <raylib.h>
#include "gui.h"
#include "cal.h"
#include <bitset>
#include <cmath>
using namespace std;

// ===== 右侧竖栏（选择先手）=====
const int SIDEBAR_W = 200;
const int BTN_X = WINDOW_W + 20;
const int BTN_W = 160;
const int BTN_H = 50;
const Rectangle BTN_PLAYER = { (float)BTN_X, 240.0f, (float)BTN_W, (float)BTN_H };
const Rectangle BTN_AI     = { (float)BTN_X, 310.0f, (float)BTN_W, (float)BTN_H };

// ===== 棋盘存储：棋盘大小 15*15=225 =====
bitset<256> blackbit;   // 黑棋（人）
bitset<256> whitebit;   // 白棋（电脑）

void init_board() {
	blackbit.reset();
	whitebit.reset();
}

// 检查 (row, col) 处刚下的棋子是否形成五连（至少 5 个）
bool check_win(bitset<256>* bit, int row, int col) {
	static const int dr[4] = { 0, 1, 1, 1 };   // 横、竖、右下、右上
	static const int dc[4] = { 1, 0, 1, -1 };

	for (int d = 0; d < 4; d++) {
		int count = 1;                          // 当前棋子本身
		for (int sign = -1; sign <= 1; sign += 2) { // 正反两个方向各数一次
			int r = row + dr[d] * sign;
			int c = col + dc[d] * sign;
			while (r >= 0 && r < BOARD_SIZE && c >= 0 && c < BOARD_SIZE
				   && (*bit)[r * BOARD_SIZE + c]) {
				count++;
				r += dr[d] * sign;
				c += dc[d] * sign;
			}
		}
		if (count >= 5) return true;
	}
	return false;
}

int main() {
	init_board();

	// 初始化 GUI 棋盘
	SetConfigFlags(FLAG_MSAA_4X_HINT);                  // 抗锯齿，线更顺滑
	InitWindow(WINDOW_W + SIDEBAR_W, WINDOW_H, "Gomoku - raylib");
	SetTargetFPS(60);

	bool humanFirst = true;         // true: 玩家先手(执黑), false: 电脑先手(执黑)
	bool humanTurn = humanFirst;    // 现在是否轮到人
	int winner = 0;                 // 0: 未结束, 1: 人胜, 2: 电脑胜

	while (!WindowShouldClose()) {
		// ---------- 0. 右侧竖栏：切换先手 ----------
		if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
			Vector2 mouse = GetMousePosition();
			if (CheckCollisionPointRec(mouse, BTN_PLAYER) && !humanFirst) {
				humanFirst = true;
				init_board();
				humanTurn = true;
				winner = 0;
			}
			if (CheckCollisionPointRec(mouse, BTN_AI) && humanFirst) {
				humanFirst = false;
				init_board();
				humanTurn = false;
				winner = 0;
			}
		}

		// ---------- 1. 轮到人：鼠标左键下黑棋 ----------
		if (humanTurn && winner == 0 && IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
			// 鼠标像素坐标 -> 离它最近的棋盘交叉点
			int col = (int)roundf((GetMouseX() - ORIGIN_X) / CELL_SIZE);
			int row = (int)roundf((GetMouseY() - ORIGIN_Y) / CELL_SIZE);

			if (row >= 0 && row < BOARD_SIZE && col >= 0 && col < BOARD_SIZE) {
				int index = row * BOARD_SIZE + col;
				if (!blackbit[index] && !whitebit[index]) {  // 该点为空才能下
					blackbit.set(index);
					if (check_win(&blackbit, row, col)) {
						winner = 1;
					} else {
						humanTurn = false;   // 轮到电脑
					}
				}
			}
		}

		// ---------- 2. 轮到电脑：只算一次，并把结果真正写回棋盘 ----------
		if (!humanTurn && winner == 0) {
			pair<int, int> move = computer_cal(&blackbit, &whitebit);
			if (move.first >= 0) {
				whitebit.set(move.first * BOARD_SIZE + move.second);
				if (check_win(&whitebit, move.first, move.second)) {
					winner = 2;
				}
			}
			humanTurn = true;   // 电脑下完，轮到人
		}

		// ---------- 3. 绘制 ----------
		BeginDrawing();
		ClearBackground(COLOR_WINDOW);
		if (humanFirst) GUI_init_board(&blackbit, &whitebit);
		else GUI_init_board(&whitebit, &blackbit);   // 电脑执黑时交换显示颜色

		// ---------- 右侧竖栏 ----------
		DrawRectangle(WINDOW_W, 0, SIDEBAR_W, WINDOW_H, { 232, 205, 165, 255 });
		DrawLine(WINDOW_W, 0, WINDOW_W, WINDOW_H, DARKBROWN);
		DrawText("First move", BTN_X, 190, 20, DARKBROWN);
		DrawRectangleRec(BTN_PLAYER, humanFirst ? Color{ 110, 160, 90, 255 } : Color{ 245, 222, 179, 255 });
		DrawRectangleLinesEx(BTN_PLAYER, 2, DARKBROWN);
		DrawText("Player first", BTN_X + 20, 257, 16, humanFirst ? RAYWHITE : DARKBROWN);
		DrawRectangleRec(BTN_AI, humanFirst ? Color{ 245, 222, 179, 255 } : Color{ 110, 160, 90, 255 });
		DrawRectangleLinesEx(BTN_AI, 2, DARKBROWN);
		DrawText("AI first", BTN_X + 45, 327, 16, humanFirst ? DARKBROWN : RAYWHITE);

		if (winner != 0) {
			const char* text = (winner == 1) ? "You win!" : "AI wins!";
			DrawRectangle(300, 440, 320, 70, Fade(RAYWHITE, 0.9f));
			DrawText(text, 330, 455, 40, (winner == 1) ? DARKGREEN : RED);
		}
		EndDrawing();
	}

	CloseWindow();
	return 0;
}
