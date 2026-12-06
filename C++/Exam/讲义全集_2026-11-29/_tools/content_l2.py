# -*- coding: utf-8 -*-
"""第 2 讲：分支、循环与数组（教材第 3--5 章，CP-03 / CP-04 / CP-05）。"""

LEC = {
    "no": "2",
    "prefix": "L2",
    "title": "第 2 讲 分支、循环与数组（第 3--5 章）",
    "usage": (
        "这一讲处理过程化题的主战场：switch 贯穿、循环边界、数组初始化与二分。"
        "按「例题全解」一节的顺序做，先遮住解答；「限时自检」一节的 20 分钟不是模拟卷。"
        "二分一定先问「有序吗」，再问「找存在、找首次还是找插入位置」。"
    ),
    "adverse": [
        "CP-03 只在 1/5 卷出现（5 分），本讲不把它排成重点，只保留判据。",
        "CP-05 部分初始化、数组名退化在往届 2/5 卷出现，样本小，不写必考。",
        "本学期考纲、题型分值、考期【待确认】；做题回执仍为 0。",
        "表 B 前两名 CP-00 / CP-17 是兜底码，合计 60.6%，已剔除，不据此排优先级。",
    ],
    "map_intro": (
        "往届 5 套复核 PASS：5 套 / 87 题 / 500 分。表 B 中 CP-04 循环 2/5 卷 7 分、"
        "CP-05 数组 2/5 卷 18 分、CP-03 分支 1/5 卷 5 分。"
        "其中数组分值最高，但样本只有 2 套，只能说「这几套里出现过」。"
    ),
    "map_rows": [
        ("S1", "switch 里 case 后面没有 break", "从匹配的 case 一直往下走，直到 break 或结束", "examples"),
        ("H1", "for 与 while 的上界写成 <n 还是 <=n", "写出前两轮和最后一轮，核对项数", "examples"),
        ("A1", "int a[10]={3,5}、sizeof(a)", "部分初始化补 0；sizeof(数组名) 给总字节数", "examples"),
        ("B1", "有序数组上找 key / 插入位置", "先验有序；按 lo<=hi 走，中点用 lo+(hi-lo)/2", "examples"),
    ],
    "map_b": [
        ("CP-05 数组 / 初始化 / 查找排序", "2/5", "18"),
        ("CP-04 循环控制", "2/5", "7"),
        ("CP-03 分支与 switch", "1/5", "5"),
    ],
    "speed": [
        ("usage", "switch 贯穿、循环边界、数组初始化", "怎么用"),
        ("map", "想知道往届哪几卷出现过", "考情地图"),
        ("method", "二分边界拿不准", "术语与方法"),
        ("examples", "要全解、要抄代码框架", "例题全解"),
        ("quiz", "想闭卷测 20 分钟", "限时自检"),
        ("answers", "做完要对答案和错因", "答案详解"),
        ("errors", "反复在边界上栽跟头", "高频错误"),
        ("cheat", "考前 30 分钟只翻一页", "本讲速查卡"),
    ],
    "speed_dest": {
        "usage": "怎么用这一讲", "map": "考情地图", "method": "术语与方法框",
        "examples": "例题全解", "quiz": "限时自检", "answers": "答案详解与验收线",
        "errors": "高频错误清单", "cheat": "本讲速查卡",
    },
    "definitions": [
        ("贯穿（fall through）", "switch 语句中某个 case 匹配后，若该分支末尾没有 break，控制流继续进入后续 case 乃至 default。",
         "像滑梯一样从匹配的那一格一路滑到底，除非中间有 break 这块挡板。"),
        ("数组名退化", "除 sizeof(数组名)、&数组名、字符串初始化字符数组等少数场合外，数组名在表达式中转换为指向首元素的指针。",
         "平时数组名就是个指针；只有在 sizeof 里它还记得自己原来有多大。"),
        ("循环不变式", "在循环每次迭代开始前与结束后都保持成立的性质，用来证明循环正确性。",
         "每轮开始时都能拍胸脯说「这条性质肯定成立」的那句话。"),
    ],
    "methods": [
        ("switch 三步法", "第一步：看 switch 表达式是不是整型 / 字符型。\n"
                      "第二步：找到第一个匹配的 case，从那里开始往下走。\n"
                      "第三步：每遇到一个 break 就跳出；没有 break 就继续贯穿，default 也照样会贯穿到后面的 case。"),
        ("二分三变体", "找存在性：while (lo <= hi)，相等立即 return mid。\n"
                    "找首次出现：相等时记 ans=mid 后继续 hi=mid-1，不要立刻停。\n"
                    "找插入位置：a[mid] < key 走 lo=mid+1，否则 hi=mid-1，循环结束返回 lo。"),
    ],
    "examples": [
        {
            "id": "L2E1", "title": "switch 贯穿",
            "prompt": "int x=2; 执行 switch(x){case 1:A; case 2:B; case 3:C break; default:D;} 写出输出。",
            "idea": "x=2 匹配 case 2，从 B 开始；case 2 没有 break，贯穿到 case 3 输出 C 后遇到 break 跳出，default 不执行。",
            "code": r"""#include <iostream>
using namespace std;
int main() {
    int x = 2;
    switch (x) {
        case 1: cout << "A";
        case 2: cout << "B";
        case 3: cout << "C"; break;
        default: cout << "D";
    }
    cout << '\n';
    return 0;
}
""",
            "analysis": "从 case 2 进入，输出 B；贯穿到 case 3 输出 C，遇到 break 跳出。"
                        "case 1 未匹配、default 被 break 挡在后面，都不执行。",
            "key": "匹配只是起点，break 才是终点；default 放前面也可能被贯穿到。",
        },
        {
            "id": "L2E2", "title": "循环边界与累加",
            "prompt": "两个 for 分别累加 i=1..5 与 i=1..4，写出 s、t。",
            "idea": "第一个条件 i<=5，累加 1+2+3+4+5；第二个条件 i<5，累加 1+2+3+4。",
            "code": r"""#include <iostream>
using namespace std;
int main() {
    int s = 0;
    for (int i = 1; i <= 5; ++i) s += i;
    int t = 0;
    for (int i = 1; i < 5; ++i) t += i;
    cout << s << " " << t << '\n';
    return 0;
}
""",
            "analysis": "s=15，t=10。把上界写成 <n 还是 <=n 差一项，"
                        "读程序时写出前两轮和最后一轮最稳。",
            "key": "边界差一项是循环题最常见失分点；手写出最后一轮再下结论。",
        },
        {
            "id": "L2E3", "title": "部分初始化与 sizeof",
            "prompt": "int a[5]={3,5}; 输出 a[0]、a[4]、sizeof(a)、元素个数。",
            "idea": "部分初始化时其余元素补 0；sizeof(数组名) 给整个数组的字节数，除以单个元素字节数得元素个数。",
            "code": r"""#include <iostream>
using namespace std;
int main() {
    int a[5] = {3, 5};
    cout << a[0] << " " << a[4] << " "
         << sizeof(a) << " " << sizeof(a) / sizeof(a[0]) << '\n';
    return 0;
}
""",
            "analysis": "a[0]=3，未显式初始化的 a[1..4] 全为 0；"
                        "int 4 字节，sizeof(a)=20，元素个数 20/4=5。",
            "key": "部分初始化补 0 不是随机值；sizeof(数组名) 是退化例外。",
        },
        {
            "id": "L2E4", "title": "冒泡排序与二分查找",
            "prompt": "把 {5,2,8,1,9} 升序排序后，用二分找 key=5 的下标。",
            "idea": "冒泡每轮把最大值冒到末尾；二分前提有序，按 lo<=hi 收缩，相等立即记录下标。",
            "code": r"""#include <iostream>
#include <algorithm>
using namespace std;
int main() {
    int a[] = {5, 2, 8, 1, 9};
    int n = 5;
    for (int i = 0; i < n - 1; ++i)
        for (int j = 0; j < n - 1 - i; ++j)
            if (a[j] > a[j + 1]) swap(a[j], a[j + 1]);
    int lo = 0, hi = n - 1, key = 5, pos = -1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (a[mid] == key) { pos = mid; break; }
        if (a[mid] < key) lo = mid + 1;
        else hi = mid - 1;
    }
    cout << a[0] << " " << a[1] << " " << a[2] << " "
         << a[3] << " " << a[4] << " pos=" << pos << '\n';
    return 0;
}
""",
            "analysis": "排序结果 1 2 5 8 9；mid 先取下标 2 正是 5，pos=2。"
                        "中点写 lo+(hi-lo)/2 避免 lo+hi 溢出。",
            "key": "二分前提有序；lo<=hi 找存在性，找首次出现时相等也要继续缩边界。",
        },
    ],
    "quiz_note": (
        "闭卷 20 分钟，4 题 × 5 分。先默写 switch 贯穿规则、循环边界、二分前提，"
        "再动笔；卡壳处（即使最后做对）记入回执表。这是讲义内练手，不是模拟卷。"
    ),
    "quiz": [
        {
            "id": "L2Q1", "points": "5", "prompt": "写出 switch 贯穿后的输出。",
            "code": r"""#include <iostream>
using namespace std;
int main() {
    int x = 4;
    switch (x) {
        case 1: cout << "A"; break;
        default: cout << "D";
        case 2: cout << "B";
    }
    cout << '\n';
    return 0;
}
""",
            "explanation": "x=4 匹配 default，输出 D；default 末尾没有 break，贯穿到 case 2 输出 B。"
                           "case 顺序不决定匹配顺序，匹配的是值相等的分支。",
        },
        {
            "id": "L2Q2", "points": "5", "prompt": "写出 do-while 执行后 s 与 i。",
            "code": r"""#include <iostream>
using namespace std;
int main() {
    int i = 0, s = 0;
    do { s += i; ++i; } while (i < 3);
    cout << s << " " << i << '\n';
    return 0;
}
""",
            "explanation": "do-while 先执行再判断：i=0,1,2 各累加一次得 3，i 增到 3 后条件 i<3 为假退出。",
        },
        {
            "id": "L2Q3", "points": "5", "prompt": "写出字符数组 sizeof 与 strlen 的结果。",
            "code": r"""#include <iostream>
#include <cstring>
using namespace std;
int main() {
    char s[] = "abc";
    cout << sizeof(s) << " " << strlen(s) << '\n';
    return 0;
}
""",
            "explanation": "字符串字面量末尾自动补 \\0，所以数组长度 4；strlen 遇到 \\0 停止，返回 3。",
        },
        {
            "id": "L2Q4", "points": "5", "prompt": "在升序 {1,3,5,7} 中求 key=4 的插入位置 lo。",
            "code": r"""#include <iostream>
using namespace std;
int main() {
    int a[] = {1, 3, 5, 7};
    int lo = 0, hi = 3, key = 4;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (a[mid] < key) lo = mid + 1;
        else hi = mid - 1;
    }
    cout << lo << '\n';
    return 0;
}
""",
            "explanation": "mid=1 时 a[1]=3<4，lo=2；mid=2 时 a[2]=5>=4，hi=1；循环结束 lo=2，"
                           "正是第一个 >=4 的位置。",
        },
    ],
    "errors": [
        "switch 的 case 忘写 break，答案从匹配分支一路贯穿到末尾。",
        "把 default 当成「最后才判」——它是值匹配，放前面也会被贯穿进入。",
        "for 上界 <n 与 <=n 写混，结果差一项。",
        "在循环体内改循环变量，导致死循环或漏项。",
        "把部分初始化数组当成随机值——未写出的元素补 0。",
        "把 sizeof(a) 的长度当成数组元素个数用，忘了除以 sizeof(a[0])。",
        "二分忘验有序，或把 lo<=hi 写成 lo<hi 漏掉单点区间。",
        "二分中点写 (lo+hi)/2，大下标时可能溢出；用 lo+(hi-lo)/2。",
        "字符数组 abc 的长度忘记含 \\0，sizeof 与 strlen 混用。",
    ],
    "cheatsheet": [
        ("switch", "表达式限整型 / 字符型；case 后是常量；无 break 就贯穿。"),
        ("default", "也是值匹配的分支，不是「最后兜底执行」；放前面也会被贯穿进入。"),
        ("for / while", "for 适合次数已知；do-while 至少执行一次。"),
        ("break / continue", "break 出最近一层循环；continue 进下一轮。"),
        ("部分初始化", "int a[10]={3,5} 其余补 0，不是随机值。"),
        ("数组名退化", "arr[i] ≡ *(arr+i)；sizeof(数组名) 是例外。"),
        ("二分", "前提有序；lo<=hi 找存在；中点 lo+(hi-lo)/2。"),
        ("插入位置", "a[mid]<key 走 lo=mid+1，否则 hi=mid-1，返回 lo。"),
        ("字符数组", "sizeof 含 \\0，strlen 不含。"),
    ],
    "global_cheat": [
        ("CP-03", "分支与 switch", "switch 限整型 / 字符型；case 无 break 会贯穿到 default。"),
        ("CP-04", "循环控制", "break 出循环、continue 进下一轮；边界差一项要手写核对。"),
        ("CP-05", "数组", "下标从 0；部分初始化补 0；数组名退化，sizeof 例外。"),
    ],
}
