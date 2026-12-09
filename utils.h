#pragma once
#include<bitset>
#include"raylib.h"
using namespace std;
inline Vector2 BoardToScreen(int row, int col);

void GUI_init_board(bitset<256>* bb, bitset<256>* wb); // 绘图函数声明

pair<int, int> computer_cal(bitset<256>* bb, bitset<256>* wb);//电脑对战声明
