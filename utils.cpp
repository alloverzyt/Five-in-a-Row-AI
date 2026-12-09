#include<raylib.h>
#include<bitset>
#include "raylib.h"
#include <vector>
#include <cmath>
#include <utility>  // for std::pair
#include <climits>  // for INT_MAX, INT_MIN
using namespace std;
//--------------------------------------
//GUI棋盘部分

// === 棋盘参数 ===
constexpr int   BOARD_SIZE = 15;                       // 15 路棋盘
constexpr float CELL_SIZE  = 60.0f;                    // 每格像素
constexpr float MARGIN     = 40.0f;                    // 边线到窗口边缘的留白

constexpr int   WINDOW_W = (int)(CELL_SIZE * (BOARD_SIZE - 1) + MARGIN * 2);
constexpr int   WINDOW_H = WINDOW_W;

// 棋盘第一条线（左上角交点）在屏幕中的位置
constexpr float ORIGIN_X = MARGIN;
constexpr float ORIGIN_Y = MARGIN;

// 颜色
const Color COLOR_BG      = { 222, 184, 135, 255 };    // 木色棋盘
const Color COLOR_LINE    = {  80,  50,  20, 255 };    // 线条 / 星位
const Color COLOR_WHITE   = { 255, 255, 255, 255 };    // 棋子白色
const Color COLOR_BLACK   = {   0,   0,   0, 255 };    // 棋子黑色
const Color COLOR_BORDER  = { 120,  80,  40, 255 };    // 外框
const Color COLOR_WINDOW  = { 245, 222, 179, 255 };    // 窗口背景

// minimax 部分参数
const int SIZE = 15;
const int WIN_SCORE = 10000000; // 连五的分数（极高）

// 内部的棋盘表示（0:空, 1:黑, 2:白）
int temp_board[15][15];

// 这是一个方向数组，用于检查8个方向（横、竖、两条斜线，分正反）
const int dx[] = { -1, 1, -1, 1, 0, 0, -1, 1 };
const int dy[] = { -1, 1, 1, -1, 1, -1, 0, 0 };

// ==== 坐标转换 ===
// (row, col) 是 0..BOARD_SIZE-1 的棋盘交点索引，返回屏幕像素坐标
inline Vector2 BoardToScreen(int row, int col) {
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

// 评估某个位置放置棋子后，该方向能得多少分
int evaluateDirection(int x, int y, int player) {
	int score = 0;
	for (int d = 0; d < 8; d += 2) { // 遍历4个主要方向（每次跳2，是因为配对的正反方向只需算一次）
		int count = 1; // 当前棋子
		int block = 0; // 被阻挡的次数
		
		// 正向寻找
		for (int i = 1; i <= 4; i++) {
			int nx=(x+dx[d]*i),ny=(y+dy[d]*i);
			if (nx < 0 || nx >= SIZE || ny < 0 || ny >= SIZE) { block++; break; }
			if (temp_board[nx][ny] == player) count++;
			else if (temp_board[nx][ny] != 0) { block++; break; } // 遇到对手
			else break; // 遇到空位
		}
		// 反向寻找
		for (int i = 1; i <= 4; i++) {
			int nx = x + dx[d+1] * i, ny = y + dy[d+1] * i;
			if (nx < 0 || nx >= SIZE || ny < 0 || ny >= SIZE) { block++; break; }
			if (temp_board[nx][ny] == player) count++;
			else if (temp_board[nx][ny] != 0) { block++; break; }
			else break;
		}
		
		// 根据连子数量和阻挡情况打分
		if (count >= 5) score += WIN_SCORE; // 连五
		else if (count == 4) {
			if (block == 0) score += 100000; // 活四
			else if (block == 1) score += 10000; // 冲四
		} else if (count == 3) {
			if (block == 0) score += 5000; // 活三
			else if (block == 1) score += 500; // 眠三
		} else if (count == 2) {
			if (block == 0) score += 200; // 活二
			else if (block == 1) score += 20;
		} else if (count == 1) {
			if (block == 0) score += 10;
		}
	}
	return score;
}

// 评估整个棋盘（AI白方视角）
int evaluateBoard() {
	int aiScore = 0, humanScore = 0;
	for (int i = 0; i < SIZE; i++) {
		for (int j = 0; j < SIZE; j++) {
			if (temp_board[i][j] == 2) { // AI是2（白）
				aiScore += evaluateDirection(i, j, 2);
			} else if (temp_board[i][j] == 1) { // 人是1（黑）
				humanScore += evaluateDirection(i, j, 1);
			}
		}
	}
	// AI 要最大化自己的分，同时减去敌人的分（防守意识）
	return aiScore - (int)(humanScore * 1.2); // 乘以1.2，让AI稍微有点防守倾向
}

// 检查周围2格内是否有棋子（剪枝优化，避免搜索没用的空角）
bool hasNeighbor(int x, int y) {
	for (int i = -2; i <= 2; i++) {
		for (int j = -2; j <= 2; j++) {
			if (i == 0 && j == 0) continue;
			int nx = x + i, ny = y + j;
			if (nx >= 0 && nx < SIZE && ny >= 0 && ny < SIZE) {
				if (temp_board[nx][ny] != 0) return true;
			}
		}
	}
	return false;
}

// Minimax 核心（depth: 搜索深度, alpha/beta: 剪枝参数, isMaximizing: 是不是AI的回合）
int minimax(int depth, int alpha, int beta, bool isMaximizing) {
	// 达到深度，返回当前局面评分
	if (depth == 0) return evaluateBoard();
	
	if (isMaximizing) {
		int maxEval = INT_MIN;
		for (int i = 0; i < SIZE; i++) {
			for (int j = 0; j < SIZE; j++) {
				if (temp_board[i][j] == 0 && hasNeighbor(i, j)) {
					temp_board[i][j] = 2; // AI 落子
					int eval = minimax(depth - 1, alpha, beta, false);
					temp_board[i][j] = 0; // 回溯
					
					maxEval = max(maxEval, eval);
					alpha = max(alpha, eval);
					if (beta <= alpha) return maxEval; // Alpha-Beta 剪枝
				}
			}
		}
		return maxEval;
	} else {
		int minEval = INT_MAX;
		for (int i = 0; i < SIZE; i++) {
			for (int j = 0; j < SIZE; j++) {
				if (temp_board[i][j] == 0 && hasNeighbor(i, j)) {
					temp_board[i][j] = 1; // 玩家落子
					int eval = minimax(depth - 1, alpha, beta, true);
					temp_board[i][j] = 0; // 回溯
					
					minEval = min(minEval, eval);
					beta = min(beta, eval);
					if (beta <= alpha) return minEval; // Alpha-Beta 剪枝
				}
			}
		}
		return minEval;
	}
}

// 假设这是你需要的返回类型
pair<int, int> computer_cal(bitset<256>* bb, bitset<256>* wb) {
	// 1. bitset 转 int 二维数组
	for (int i = 0; i < 225; i++) {
		int r = i / 15;
		int c = i % 15;
		if ((*bb)[i]) temp_board[r][c] = 1;
		else if ((*wb)[i]) temp_board[r][c] = 2;
		else temp_board[r][c] = 0;
	}
	
	// 2. 如果是开局第一步（棋盘全空），直接下天元（7,7）
	bool isEmpty = true;
	for (int i = 0; i < 225; i++) if ((*bb)[i] || (*wb)[i]) isEmpty = false;
	if (isEmpty) return {7, 7};
	
	// 3. 开始搜索
	int bestScore = INT_MIN;
	pair<int, int> bestMove = {-1, -1};
	
	// 五子棋分支极多，深度设 2 或 3 就足够了，太高会卡顿
	int searchDepth = 3; 
	
	for (int i = 0; i < SIZE; i++) {
		for (int j = 0; j < SIZE; j++) {
			if (temp_board[i][j] == 0 && hasNeighbor(i, j)) {
				temp_board[i][j] = 2; // 试探落子
				// 调用 minimax 找对方（Min层）可能的应对
				int moveScore = minimax(searchDepth - 1, INT_MIN, INT_MAX, false);
				temp_board[i][j] = 0; // 撤销试探
				
				if (moveScore > bestScore) {
					bestScore = moveScore;
					bestMove = {i, j};
				}
			}
		}
	}
	
	// 4. 如果没找到（极端情况），随便下个空位
	if (bestMove.first == -1) {
		for (int i = 0; i < SIZE; i++) {
			for (int j = 0; j < SIZE; j++) {
				if (temp_board[i][j] == 0) return {i, j};
			}
		}
	}
	
	return bestMove; // 返回坐标 (行, 列)
}
