// 密钥循环移位加密：只用 p / q / s 三个指针访问明文、密钥、密文
// 约束：除变量定义与输入外，不使用任何数组下标法（如 plain[i]、key[j]、s[k]）
#include <iostream>
using namespace std;

int main() {
    int t;
    cin >> t;

    while (t--) {
        // 变量定义：此处允许用数组存缓冲区
        char plain[64], key[64], cipher[64];

        // 三个指针：明文读指针 p、密钥读指针 q、密文写指针 s
        char *p = plain;
        char *q = key;
        char *s = cipher;
        char *khead = key;   // 记住密钥头，q 走到末尾时回跳

        // 输入数据：直接读入指针指向的缓冲区
        cin >> p;
        cin >> q;

        while (*p != '\0') {
            // 密钥已用完但明文未结束 -> q 跳回密钥头（题目提示）
            if (*q == '\0') {
                q = khead;
            }

            int shift = *q - '0';   // 当前密钥位就是偏移量

            // 小写字母：在 a..z 内循环偏移
            if (*p >= 'a' && *p <= 'z') {
                *s = char('a' + (*p - 'a' + shift) % 26);
            }
            // 若输入含大写字母：在 A..Z 内循环偏移（保持大小写）
            else if (*p >= 'A' && *p <= 'Z') {
                *s = char('A' + (*p - 'A' + shift) % 26);
            }
            // 非字母原样保留
            else {
                *s = *p;
            }

            ++p;
            ++q;
            ++s;
        }

        *s = '\0';                // 密文串收尾
        cout << cipher << '\n';   // 数组名退化为指针输出，不是下标法
    }

    return 0;
}
