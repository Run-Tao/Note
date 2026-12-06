# -*- coding: utf-8 -*-
"""第 4 讲：结构体与模块化（教材第 8--9 章，CP-08 / CP-09）。"""

LEC = {
    "no": "4",
    "prefix": "L4",
    "title": "第 4 讲 结构体与模块化（第 8--9 章）",
    "usage": (
        "这一讲处理「数据打包」与「多文件」：结构体访问、链表插入删除、头文件声明与源文件定义。"
        "按「例题全解」一节的顺序做，先遮住解答自己算；「限时自检」一节的 20 分钟不是模拟卷。"
        "链表题先在草稿纸上画出结点箭头，再决定哪根指针先接。"
    ),
    "adverse": [
        "表 B 中 CP-08 结构体 / 链表 2/5 卷 3 题 15 分、CP-09 模块化 2/5 卷 2 题 3 分，样本小。",
        "模块化在多文件场景才完整呈现；本讲用单文件代码演示 extern / static 语义，多文件编译需另做实验。",
        "本学期考纲、题型分值、考期【待确认】；做题回执仍为 0。",
        "CP-00 / CP-17 兜底码合计 60.6%，已剔除，不据此排优先级。",
    ],
    "map_intro": (
        "往届 5 套复核 PASS：5 套 / 87 题 / 500 分。结构体 / 链表在 2/5 卷出现，3 题 15 分；"
        "模块化 / extern / static 在 2/5 卷出现，2 题 3 分。链表有题但样本不足，"
        "【我的判断】要会画指针变化，不押具体分值。"
    ),
    "map_rows": [
        ("S1", "struct 默认 public、class 默认 private", "先判默认访问，再看有没有显式 public", "examples"),
        ("S2", "p->member 与 (*p).member", "指针用 ->，对象用 .；先解引用再取成员", "examples"),
        ("L1", "单链表插入 / 删除结点", "先接后面再断前面；删除后 delete", "examples"),
        ("M1", "extern / static、undefined reference", "头声明源定义；链接错找定义，编译错找声明", "examples"),
    ],
    "map_b": [
        ("CP-08 结构体 / 链表", "2/5", "15"),
        ("CP-09 模块化 / extern / static", "2/5", "3"),
    ],
    "speed": [
        ("usage", "结构体、->、链表、extern", "怎么用"),
        ("map", "想知道往届哪几卷出现过", "考情地图"),
        ("method", "插入删除顺序拿不准", "术语与方法"),
        ("examples", "要全解、要抄代码框架", "例题全解"),
        ("quiz", "想闭卷测 20 分钟", "限时自检"),
        ("answers", "做完要对答案和错因", "答案详解"),
        ("errors", "反复在指针接线上栽跟头", "高频错误"),
        ("cheat", "考前 30 分钟只翻一页", "本讲速查卡"),
    ],
    "speed_dest": {
        "usage": "怎么用这一讲", "map": "考情地图", "method": "术语与方法框",
        "examples": "例题全解", "quiz": "限时自检", "answers": "答案详解与验收线",
        "errors": "高频错误清单", "cheat": "本讲速查卡",
    },
    "definitions": [
        ("结构体", "struct 是把多个不同类型的数据成员打包成一个整体的用户自定义类型；默认访问权限是 public。",
         "自己用胶带把几样东西捆成一个包，包里每样东西都有自己的名字。"),
        ("头结点", "链表最前面不存有效数据的结点，next 指向第一个有效结点；有头结点时插入删除不必特判空表。",
         "队伍最前面站一个不带号码的引导员，后面才是真正排队的人。"),
        ("extern", "extern 声明一个变量或函数已在别处定义，本处只是引用，不分配存储。",
         "先登记「这个东西在别的房间」，编译这间房时别报错，链接时再去别的房间找。"),
    ],
    "methods": [
        ("链表插入删除两步法", "插入：先让新结点 s->next = pos->next（接后面），再 pos->next = s（接前面）。"
                          "顺序反了会丢掉后半条链。\n"
                          "删除：先让 prev->next = del->next（绕过），再 delete del（释放）。\n"
                          "遍历条件用 p != nullptr（或简写 p），别写 p->next，否则最后一个结点漏处理。"),
        ("编译错与链接错分流", "编译错：'xxx' was not declared —— 没声明、没包含头文件、名字拼错。\n"
                          "链接错：undefined reference to xxx —— 声明有了但定义没找到，或源文件没一起编译。\n"
                          "头文件放声明，源文件放定义；#ifndef / #define / #endif 防止重复包含。"),
    ],
    "examples": [
        {
            "id": "L4E1", "title": "struct 与 class 的默认访问",
            "prompt": "struct S 与 class C 各有一个 int 成员，写出对象访问与指针访问输出。",
            "idea": "struct 默认 public 可直接访问；class 默认 private，必须显式写 public；p->x 等价 (*p).x。",
            "code": r"""#include <iostream>
using namespace std;
struct S { int x; };
class C { public: int x; };
int main() {
    S s{3};
    S* p = &s;
    C c{4};
    cout << s.x << " " << p->x << " " << c.x << '\n';
    return 0;
}
""",
            "analysis": "s.x=3；p 指向 s，p->x 就是 (*p).x=3；c.x=4 因为 C 里显式写了 public。",
            "key": "struct 默认 public、class 默认 private；指针用 ->，对象用 .。",
        },
        {
            "id": "L4E2", "title": "单链表尾插与遍历",
            "prompt": "用头结点依次尾插 10、20、30，再遍历输出。",
            "idea": "维护 cur 指向当前最后一个结点；每次 cur->next = new Node(v)，然后 cur 前移。遍历从 head.next 开始。",
            "code": r"""#include <iostream>
using namespace std;
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
int main() {
    Node head(0);
    Node* cur = &head;
    for (int v : {10, 20, 30}) {
        cur->next = new Node(v);
        cur = cur->next;
    }
    Node* p = head.next;
    while (p) {
        cout << p->data;
        p = p->next;
        if (p) cout << " ";
    }
    cout << '\n';
    return 0;
}
""",
            "analysis": "尾插保持原顺序 10 20 30；遍历条件 p（即 p != nullptr）保证最后一个结点也被处理，"
                        "末尾空格用 if (p) 控制。",
            "key": "尾插维护 cur；遍历条件写 p，不写 p->next。",
        },
        {
            "id": "L4E3", "title": "单链表删除指定值",
            "prompt": "在 10 20 30 的链表中删除值为 20 的结点，输出剩余结点。",
            "idea": "用 prev 从 head 出发，找 prev->next->data == 20；绕过该结点后 delete 释放。",
            "code": r"""#include <iostream>
using namespace std;
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
int main() {
    Node head(0);
    Node* cur = &head;
    for (int v : {10, 20, 30}) {
        cur->next = new Node(v);
        cur = cur->next;
    }
    Node* prev = &head;
    while (prev->next && prev->next->data != 20) prev = prev->next;
    if (prev->next) {
        Node* del = prev->next;
        prev->next = del->next;
        delete del;
    }
    Node* p = head.next;
    while (p) {
        cout << p->data;
        p = p->next;
        if (p) cout << " ";
    }
    cout << '\n';
    return 0;
}
""",
            "analysis": "prev 停在 10，prev->next 是 20；把 prev->next 改成 20 的 next（30），"
                        "再 delete 掉 20，剩下 10 30。",
            "key": "删除先绕过再释放；不 delete 就是内存泄漏。",
        },
        {
            "id": "L4E4", "title": "全局 / static 全局的作用域",
            "prompt": "全局变量 g 与 static 全局变量 s 各自增一次，写出输出。",
            "idea": "普通全局变量有外部链接，extern 可跨文件引用；static 全局变量只有内部链接，限本文件使用。",
            "code": r"""#include <iostream>
using namespace std;
int g = 1;
static int s = 2;
void inc() { ++g; ++s; }
int main() {
    inc();
    cout << g << " " << s << '\n';
    return 0;
}
""",
            "analysis": "两个变量都在本文件内自增一次：g 从 1 变 2，s 从 2 变 3。"
                        "区别在于链接属性：g 可被别的 .cpp 用 extern 引用，s 不行。",
            "key": "头声明源定义；static 全局限本文件，extern 只是「别处有定义」。",
        },
    ],
    "quiz_note": (
        "闭卷 20 分钟，4 题 × 5 分。先默写 p->m 等价式、链表插入删除顺序、"
        "编译错 / 链接错分流，再动笔；卡壳处记入回执表。这是讲义内练手，不是模拟卷。"
    ),
    "quiz": [
        {
            "id": "L4Q1", "points": "5", "prompt": "写出 p->x 与 (*p).x 的结果。",
            "code": r"""#include <iostream>
using namespace std;
struct P { int x; };
int main() {
    P a{5};
    P* p = &a;
    cout << p->x << " " << (*p).x << '\n';
    return 0;
}
""",
            "explanation": "p 指向 a，p->x 是 (*p).x 的简写，两者都是 5。",
        },
        {
            "id": "L4Q2", "points": "5", "prompt": "用头插法插入 1、2，写出遍历结果。",
            "code": r"""#include <iostream>
using namespace std;
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
int main() {
    Node head(0);
    for (int v : {1, 2}) {
        Node* s = new Node(v);
        s->next = head.next;
        head.next = s;
    }
    Node* p = head.next;
    while (p) {
        cout << p->data;
        p = p->next;
        if (p) cout << " ";
    }
    cout << '\n';
    return 0;
}
""",
            "explanation": "头插把新结点放在最前面：插 1 得 1，插 2 得 2 1。"
                           "先 s->next=head.next 再 head.next=s，顺序反了会丢链。",
        },
        {
            "id": "L4Q3", "points": "5", "prompt": "static 局部变量的跨调用累计值。",
            "code": r"""#include <iostream>
using namespace std;
void f() { static int n = 0; ++n; cout << n; }
int main() { f(); f(); cout << '\n'; return 0; }
""",
            "explanation": "static 局部变量只在第一次进入时初始化，之后跨调用保留；两次输出 1 和 2。",
        },
        {
            "id": "L4Q4", "points": "5", "prompt": "extern 声明后使用别处定义的全局变量。",
            "code": r"""#include <iostream>
using namespace std;
extern int g;
int g = 7;
int main() {
    cout << g << '\n';
    return 0;
}
""",
            "explanation": "extern int g 是声明，int g=7 是定义；同一文件里两者可以并存，输出 7。"
                           "跨文件时声明放头文件、定义放一个源文件。",
        },
    ],
    "errors": [
        "把 struct 与 class 的默认访问记反，误以为 struct 也是 private。",
        "指针忘写 -> 而写点号，或对象误用 ->。",
        "链表插入时先写 pos->next=s 再写 s->next=pos->next，后半条链丢失。",
        "删除结点后忘 delete，造成内存泄漏。",
        "遍历链表条件写 p->next，最后一个结点漏处理。",
        "头插与尾插顺序记混：头插逆序、尾插保持原序。",
        "把 static 全局变量误以为跨文件可见——它只有内部链接。",
        "把 extern 声明当成定义，重复定义导致链接重定义错。",
        "看到 undefined reference 去找语法错误——其实是链接错，没找到定义。",
        "头文件里放函数定义又没加 include guard，重复包含导致重定义。",
    ],
    "cheatsheet": [
        ("struct / class", "struct 默认 public，class 默认 private。"),
        ("成员访问", "对象用 .，指针用 ->，p->m ≡ (*p).m。"),
        ("链表插入", "先 s->next=pos->next，再 pos->next=s。"),
        ("链表删除", "先 prev->next=del->next，再 delete del。"),
        ("遍历", "while (p) 不写 while (p->next)，否则漏最后一个。"),
        ("头插 / 尾插", "头插逆序、尾插保序。"),
        ("static 全局", "内部链接，只在本文件可见；static 局部跨调用保留。"),
        ("extern", "只声明不分配存储；定义在别处。"),
        ("错误分流", "not declared = 编译错；undefined reference = 链接错。"),
        ("头文件", "放声明；#ifndef / #define / #endif 防重复包含。"),
    ],
    "global_cheat": [
        ("CP-08", "结构体 / 链表", "p->m ≡ (*p).m；链表插入先接后、删除先绕后释放。"),
        ("CP-09", "模块化", "头声明源定义；static 限本文件；undefined reference 是链接错。"),
    ],
}
