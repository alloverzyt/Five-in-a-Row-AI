#include "cal.h"
#include <bitset>
#include <vector>
#include <cmath>
#include <utility>  // for std::pair
#include <climits>  // for INT_MAX, INT_MIN
#include <algorithm> // for std::max, std::min
using namespace std;

// minimax 部分参数
const int SIZE = 15;
const int WIN_SCORE = 10000000; // 连五的分数（极高）

// 内部的棋盘表示（0:空, 1:黑, 2:白）
int temp_board[15][15];

// 这是一个方向数组，用于检查8个方向（横、竖、两条斜线，分正反）
const int dx[] = { -1, 1, -1, 1, 0, 0, -1, 1 };
const int dy[] = { -1, 1, 1, -1, 1, -1, 0, 0 };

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
	int searchDepth = 4; 
	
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
