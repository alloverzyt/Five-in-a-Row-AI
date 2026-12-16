#pragma once
#include <bitset>
#include <utility>

// 核心 AI 接口：根据当前黑白棋局面，返回电脑（白棋）下一步的坐标 (行, 列)
std::pair<int, int> computer_cal(std::bitset<256>* bb, std::bitset<256>* wb);
