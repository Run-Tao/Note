# -*- coding: utf-8 -*-
"""第 3 讲：函数与指针（教材第 6--7 章，CP-06 / CP-07）。"""

LEC = {
    "no": "3",
    "prefix": "L3",
    "title": "第 3 讲 函数与指针（第 6--7 章）",
    "usage": (
        "这一讲只问两件事：谁改了实参？指针指向的是谁？"
        "按「例题全解」一节的顺序做，先遮住解答自己算；「限时自检」一节的 20 分钟不是模拟卷。"
        "函数题先画出「实参—形参」的箭头，指针题先画出「指针—所指对象」的箭头。"
    ),
    "adverse": [
        "表 B 中 CP-06 函数 3/5 卷 9 题 40 分、CP-07 指针 2/5 卷 5 题 9 分，卷类混杂，不写必考。",
        "往届递归线索互相矛盾：2016 卷有递归编程，2024 春手划把 6.10 划掉；【我的判断】递归要会写但别押分值。",
        "本学期考纲、题型分值、考期【待确认】；做题回执仍为 0。",
        "CP-00 / CP-17 兜底码合计 60.6%，已剔除，不据此排优先级。",
    ],
    "map_intro": (
        "往届 5 套复核 PASS：5 套 / 87 题 / 500 分。函数 / 参数传递 / 递归在 3/5 卷出现，"
        "共 9 题 40 分，是判定完整的三卷共同考点；指针 / const 在 2/5 卷出现，5 题 9 分。"
        "这是往届描述，不是本学期承诺。"
    ),
    "map_rows": [
        ("F1", "swap 三个版本、引用形参", "先判形参是副本还是别名，再决定实参变不变", "examples"),
        ("F2", "默认参数 + 函数重载", "默认参数从右往左连续；重载看参数类型与个数", "examples"),
        ("R1", "递归求阶乘 / Fibonacci", "先写出口，再写把问题缩小的递推式", "examples"),
        ("P1", "const 在 * 左侧或右侧、二级指针", "看 const 管的是指针还是所指对象", "examples"),
    ],
    "map_b": [
        ("CP-06 函数 / 参数传递 / 递归", "3/5", "40"),
        ("CP-07 指针 / const / 指针与数组", "2/5", "9"),
    ],
    "speed": [
        ("usage", "形参是值 / 指针 / 引用", "怎么用"),
        ("map", "想知道往届哪几卷出现过", "考情地图"),
        ("method", "递归或 const 位置拿不准", "术语与方法"),
        ("examples", "要全解、要抄代码框架", "例题全解"),
        ("quiz", "想闭卷测 20 分钟", "限时自检"),
        ("answers", "做完要对答案和错因", "答案详解"),
        ("errors", "反复在传参与地址上栽跟头", "高频错误"),
        ("cheat", "考前 30 分钟只翻一页", "本讲速查卡"),
    ],
    "speed_dest": {
        "usage": "怎么用这一讲", "map": "考情地图", "method": "术语与方法框",
        "examples": "例题全解", "quiz": "限时自检", "answers": "答案详解与验收线",
        "errors": "高频错误清单", "cheat": "本讲速查卡",
    },
    "definitions": [
        ("引用", "引用是已存在对象的别名，声明时必须初始化，之后不能再改绑定到别的对象；对引用的操作直接作用于原对象。",
         "给同一个盒子再贴一张标签，写标签就是写盒子本身。"),
        ("悬垂指针", "指针所指对象已被释放或已离开作用域，指针仍保存旧地址，继续解引用是未定义行为。",
         "门牌号还在，房子已经拆了；拿着旧门牌号进去出事。"),
        ("二级指针", "指向指针的指针，int** pp = &p; 中 *pp 得到指针 p，**pp 才得到最终整数值。",
         "第一层拆开是指针，第二层拆开才是数。"),
    ],
    "methods": [
        ("传参三选一决策树", "不改实参：用 const T&，无拷贝又安全。\n"
                         "要改实参且类型是对象：用 T&，语法最简。\n"
                         "要改指针本身（让它指向别处）：用 T** 或 T*&。\n"
                         "值传递只是副本，函数里怎么改都不影响实参。"),
        ("递归两要素与 const 三位置", "递归：先写出口（n<=1 返回什么），再写递推式（把 n 变成 n-1）。\n"
                                 "const int* p：const 在 * 左边，所指对象不可改，p 可以改指向。\n"
                                 "int* const p：const 在 * 右边，p 不可改指向，所指对象可以改。\n"
                                 "const int* const p：两者都不可改。"),
    ],
    "examples": [
        {
            "id": "L3E1", "title": "交换函数的三种写法",
            "prompt": "值传递、指针传递、引用传递各写一个 swap，观察 x、y 的变化。",
            "idea": "值传递拿到的只是副本；指针传递通过解引用改原地址；引用是别名，直接改原对象。",
            "code": r"""#include <iostream>
using namespace std;
void byVal(int a, int b) { int t = a; a = b; b = t; }
void byPtr(int* a, int* b) { int t = *a; *a = *b; *b = t; }
void byRef(int& a, int& b) { int t = a; a = b; b = t; }
int main() {
    int x = 1, y = 2;
    byVal(x, y);
    cout << x << y;
    byPtr(&x, &y);
    cout << " " << x << y;
    byRef(x, y);
    cout << " " << x << y << '\n';
    return 0;
}
""",
            "analysis": "byVal 不动 x、y，仍是 1 2；byPtr 交换成 2 1；byRef 再交换回 1 2。"
                        "判断依据不是函数体写了什么，而是形参拿到的是副本还是别名。",
            "key": "值传副本、指针改地址内容、引用是别名；不改就 const T&。",
        },
        {
            "id": "L3E2", "title": "默认参数与函数重载",
            "prompt": "int f(int a, int b=2) 与 double f(double a, double b=2.0)，输出 f(3)、f(3,4)、f(1.5)。",
            "idea": "默认参数只在声明里给一次且从右往左连续；重载靠参数类型与个数区分，不能只靠返回值。",
            "code": r"""#include <iostream>
using namespace std;
int f(int a, int b = 2) { return a + b; }
double f(double a, double b = 2.0) { return a + b; }
int main() {
    cout << f(3) << " " << f(3, 4) << " " << f(1.5) << '\n';
    return 0;
}
""",
            "analysis": "f(3) 两个实参都 int，b 取默认 2，得 5；f(3,4)=7；"
                        "f(1.5) 实参是 double，匹配 double 版本，b=2.0，得 3.5。",
            "key": "默认参数从右往左连续；重载看实参类型，不看返回值。",
        },
        {
            "id": "L3E3", "title": "递归：阶乘与 Fibonacci",
            "prompt": "分别求 fact(5) 与 fib(6)。",
            "idea": "阶乘出口 n<=1 返回 1，递推 n*fact(n-1)；Fibonacci 出口 n<2 返回 n，递推 fib(n-1)+fib(n-2)。",
            "code": r"""#include <iostream>
using namespace std;
int fact(int n) { return n <= 1 ? 1 : n * fact(n - 1); }
int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
int main() {
    cout << fact(5) << " " << fib(6) << '\n';
    return 0;
}
""",
            "analysis": "fact(5)=120；fib(6)=fib(5)+fib(4)=5+3=8。"
                        "读递归题先写两层调用栈，别心算跳步。",
            "key": "递归先写出口再写递推；漏出口就栈溢出。",
        },
        {
            "id": "L3E4", "title": "const 位置、二级指针与动态内存",
            "prompt": "改 a、换 p 指向、走数组、用二级指针，再分配一个堆上 int。写出输出。",
            "idea": "*p=30 改的是 a；p=&b 只换指向；q+2 走两个 int；**pp 先取 p 再取所指；new/delete 配对。",
            "code": r"""#include <iostream>
using namespace std;
int main() {
    int a = 10, b = 20;
    int* p = &a;
    *p = 30;
    p = &b;
    int arr[3] = {1, 2, 3};
    int* q = arr;
    const int* cp = &a;
    int* const pc = &a;
    int** pp = &p;
    cout << *p << " " << *(q + 2) << " " << **pp << " "
         << *cp << " " << *pc;
    int* h = new int(7);
    cout << " " << *h;
    delete h;
    h = nullptr;
    cout << '\n';
    return 0;
}
""",
            "analysis": "*p 现在是 b 的值 20；arr[2]=3；**pp 等于 *p=20；"
                        "cp 与 pc 都指向 a，a 已被改为 30；堆上 int 为 7。",
            "key": "const 在 * 左边管所指、右边管指针；new 配 delete，new[] 配 delete[]。",
        },
    ],
    "quiz_note": (
        "闭卷 20 分钟，4 题 × 5 分。先默写「值 / 指针 / 引用」判据和 const 三位置，"
        "再动笔；卡壳处（即使最后做对）记入回执表。这是讲义内练手，不是模拟卷。"
    ),
    "quiz": [
        {
            "id": "L3Q1", "points": "5", "prompt": "值传递能否改实参？写出输出。",
            "code": r"""#include <iostream>
using namespace std;
void f(int x) { x = 9; }
int main() {
    int a = 1;
    f(a);
    cout << a << '\n';
    return 0;
}
""",
            "explanation": "形参 x 是 a 的副本，改 x 不影响 a；输出 1。想改实参得用 int& 或 int*。",
        },
        {
            "id": "L3Q2", "points": "5", "prompt": "引用传递能否改实参？写出输出。",
            "code": r"""#include <iostream>
using namespace std;
void f(int& x) { x = 9; }
int main() {
    int a = 1;
    f(a);
    cout << a << '\n';
    return 0;
}
""",
            "explanation": "x 是 a 的别名，改 x 就是改 a；输出 9。",
        },
        {
            "id": "L3Q3", "points": "5", "prompt": "数组形参退化后，sizeof 行为如何？写出两个判断值。",
            "code": r"""#include <iostream>
using namespace std;
bool f(int a[]) { return sizeof(a) == sizeof(int*); }
int main() {
    int arr[4] = {1, 2, 3, 4};
    cout << f(arr) << " " << sizeof(arr) / sizeof(arr[0]) << '\n';
    return 0;
}
""",
            "explanation": "数组作形参退化为指针，sizeof(a)==sizeof(int*) 为真输出 1；"
                           "在 main 里数组名未退化，元素个数为 4。",
        },
        {
            "id": "L3Q4", "points": "5", "prompt": "通过二级指针改写变量，写出 a、*p、**pp。",
            "code": r"""#include <iostream>
using namespace std;
int main() {
    int a = 5;
    int* p = &a;
    int** pp = &p;
    **pp = 8;
    cout << a << " " << *p << " " << **pp << '\n';
    return 0;
}
""",
            "explanation": "pp 指向 p，*pp 就是 p，**pp 就是 a；改写后三者都是 8。",
        },
    ],
    "errors": [
        "写 swap 用值传递，以为函数里换了实参就换了。",
        "默认参数在定义和声明里各写一次，编译报重复默认实参。",
        "默认参数不是从右往左连续，编译报错。",
        "重载只改返回值类型——不构成重载。",
        "递归漏出口或递推没缩小问题，栈溢出。",
        "返回局部变量的引用 / 指针，函数返回后成悬垂。",
        "把 const int* p 与 int* const p 记反：前者管所指、后者管指针。",
        "new[] 配 delete（漏中括号）或 new 配 delete[]，未定义行为。",
        "delete 后继续用指针——指针不会自动置空。",
        "数组作形参后还用 sizeof(a) 当元素个数——已经退化成指针。",
    ],
    "cheatsheet": [
        ("值传递", "形参是副本，函数内改动不影响实参。"),
        ("指针传递", "通过 *p 改所指对象；要改指针本身得传 T** 或 T*&。"),
        ("引用传递", "别名，直接改原对象；不改就 const T&。"),
        ("默认参数", "从右往左连续，只在声明给一次。"),
        ("重载", "看参数类型与个数；返回值不同不算。"),
        ("递归", "先出口后递推；每层调用栈手写两轮。"),
        ("const 位置", "const 在 * 左边管所指，右边管指针。"),
        ("二级指针", "**pp 才是最终值。"),
        ("动态内存", "new 配 delete，new[] 配 delete[]，delete 后置空。"),
        ("数组形参", "退化为指针，长度必须另传 n。"),
    ],
    "global_cheat": [
        ("CP-06", "函数", "值传副本 / 指针改地址 / 引用是别名；默认参数右起连续；递归先写出口。"),
        ("CP-07", "指针", "& 取址、* 解引用；const 在 * 左管所指、在右管指针；**pp 才是值。"),
    ],
}
