# -*- coding: utf-8 -*-
"""链表专题讲义（教材第 8 章，CP-08）。

证据来源：全库 51 份 PDF 文本扫描 + exam_items.json。
命中 4 份原件（2007-2008-2、2014-2015-2、考试样卷、最新复习考试题），
其中样卷 Q10 与复习题 Q32 是同一道题，去重后 4 条独立证据。
"""

LEC = {
    "no": "LL",
    "prefix": "LL",
    "title": "链表专题讲义（第 8 章 · CP-08）",
    "usage": (
        "这一讲只处理一件事：单链表的指针接线。先记住一句话——插入先接后断、删除先绕后放。"
        "按「例题全解」顺序做，先遮住解答在草稿纸上画结点箭头，再决定哪根指针先动。"
        "「限时自检」20 分钟是讲义内练手，不是模拟卷；卡壳处写进回执表。"
    ),
    "adverse": [
        "表 B 口径 CP-08 结构体 / 链表仅 2/5 卷 3 题 15 分（3.0%），样本小，不押具体分值。",
        "全库扫描 51 份 PDF，仅 4 份含链表题；考试样卷 Q10 与最新复习题 Q32 是同一道题，去重后 4 条独立证据。",
        "订正：exam_items.json 把 2014-2015-2 第 3 题描述成「稀疏矩阵存储(结构体/数组)」，"
        "原始卷实为「带头结点的单链表，按行序再列序有序插入」；本讲义按原始卷措辞。",
        "本学期考纲、题型分值、考期【待确认】；做题回执仍为 0，本讲义例题排序是考法复发排序，不是正确率排序。",
        "CP-00 / CP-17 兜底码合计 60.6%，是数据缺口不是考点，已剔除，不据此排优先级。",
    ],
    "map_intro": (
        "全库逐份扫描后，链表证据共 4 条独立题（另 1 条重复）：2007-2008-2 选择第 2 题后插语句（2 分）、"
        "2014-2015-2 选择第 5 题循环链表尾结点条件（2 分）、2014-2015-2 编程第 3 题稀疏矩阵三元组有序插入（12 分）、"
        "考试样卷选择第 10 题尾结点后接新结点（2 分）。考法高度集中在「指针接线顺序」与「循环链表判尾」，"
        "【我的判断】画箭头比背代码更重要。"
    ),
    "map_rows": [
        ("L1", "在 S 所指结点后插入 T", "先 T->next=S->next，再 S->next=T", "examples"),
        ("L2", "rear 指向尾结点，把 p 链到表尾", "rear->next=p; rear=p; 两句不能反", "examples"),
        ("L3", "循环单链表判断 P 是尾结点", "条件是 P->next==head，不是 NULL", "examples"),
        ("L4", "带头结点链表按序插入", "先找前驱 prev，再接新结点，先接后断", "examples"),
        ("L5", "删除指定值的结点", "prev->next=del->next 后再 delete del", "examples"),
    ],
    "map_b": [
        ("CP-08 结构体 / 链表（5 套口径）", "2/5", "15"),
        ("全库扫描独立链表题（去重后）", "4 条", "18"),
    ],
    "speed": [
        ("usage", "链表题不知道从哪下手", "怎么用"),
        ("map", "想知道往届怎么考链表", "考情地图"),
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
        ("结点", "链表的基本存储单元，含数据域与指向下一个结点的指针域；C++ 里用 struct 定义。",
         "一节火车车厢：前半截装货（数据），后半截有挂钩（next）连下一节。"),
        ("头结点", "链表最前面不存有效数据的结点，它的 next 指向第一个有效结点；有头结点时插入删除不必特判空表。",
         "队伍最前面站一个不带号码的引导员，后面才是真正排队的人。"),
        ("尾结点", "单链表中 next 为 nullptr 的结点；循环链表中 next 指回头结点的那个结点。",
         "队伍最后一个人：普通队伍后面没人，圆圈队伍后面又绕回引导员。"),
        ("前驱 / 后继", "若 p->next == q，则 p 是 q 的前驱，q 是 p 的后继。",
         "排在你前面的人 / 后面的人；要插到 q 前面，必须先找到 q 的前驱。"),
        ("循环链表", "把尾结点的 next 指回头结点，整条链首尾相接成环；判断尾结点用 p->next==head。",
         "队伍首尾接起来绕圈，所以没有真正的队尾，只有「下一个就回到起点」的那个人。"),
        ("有序插入", "按给定关键字（如行号、列号）把新结点插到链表中，使全表保持升序。",
         "按号码排队插队：从头走到第一个比自己大的位置前面站定，不能随便站。"),
    ],
    "methods": [
        ("插入两步法（先接后断）", "在 pos 后插入 s：第一步 `s->next = pos->next`（新结点先接住后半条链）；"
         "第二步 `pos->next = s`（前半条链接到新结点）。\n"
         "顺序反过来先写 `pos->next = s`，后半条链的地址就丢了，后半表永久失联。\n"
         "头插是特例：`s->next = head.next; head.next = s;`；尾插要维护 cur/rear 指向当前最后一个结点。"),
        ("删除两步法（先绕后放）", "删除 del：先让前驱绕过它 `prev->next = del->next`，再 `delete del` 释放内存。\n"
         "只绕不删是内存泄漏；只删不绕会让链表指向已释放的内存。\n"
         "找前驱的循环务必写成 `while (prev->next && prev->next->data != x)`，"
         "先判 prev->next 非空再解引用，否则删最后一个结点时会访问空指针。"),
        ("遍历与判尾", "普通单链表遍历条件写 `while (p)`，即 p 非空；不要写 `while (p->next)`，"
         "否则最后一个结点不进循环体。\n"
         "循环链表头结点为 head 时，尾结点满足 `p->next == head`（对应 2014 选择第 5 题答案 C）；"
         "遍历一周的终止条件是 `p != head`，写成 `while (p)` 会死循环。"),
        ("有序插入找前驱", "仍用插入两步法，但要先找到「第一个应该排在新结点之后」的结点 its 前驱：\n"
         "`while (prev->next && prev->next->key < newkey) prev = prev->next;`\n"
         "复合关键字（先行后列）用 `r < R || (r == R && c < C)` 判断，"
         "不能只比行号——同行内的列序会乱（对应 2014 编程第 3 题）。"),
    ],
    "examples": [
        {
            "id": "LLE1", "title": "尾插法建表并遍历（2014 编程题的建表步）",
            "prompt": "用带头结点的单链表依次尾插 10、20、30，再遍历输出所有结点。",
            "idea": "维护 cur 指向当前最后一个结点；每次 cur->next = new Node(v) 后 cur 前移。"
                    "遍历从 head.next 开始，条件写 p（非空）。",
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
    for (Node* p = head.next; p; p = p->next) {
        cout << p->data;
        if (p->next) cout << " ";
    }
    cout << '\n';
    return 0;
}
""",
            "analysis": "尾插保持输入顺序 10 20 30；遍历条件 p 保证最后一个结点被处理，"
                        "if (p->next) 控制末尾空格。",
            "key": "尾插维护 cur；遍历条件写 p，不写 p->next。",
        },
        {
            "id": "LLE2", "title": "在 S 所指结点后插入 T（2007-2008-2 选择第 2 题）",
            "prompt": "单链表 10 20 30，S 指向 data==20 的结点，在 S 之后插入新结点 T(99)，输出整表。",
            "idea": "原题四个选项里正确的是「T->next = S->next; S->next = T;」。"
                    "先让 T 接住后半表，再让 S 指向 T；顺序反了 30 就丢了。",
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
    Node* S = head.next->next;
    Node* T = new Node(99);
    T->next = S->next;
    S->next = T;
    for (Node* p = head.next; p; p = p->next) {
        cout << p->data;
        if (p->next) cout << " ";
    }
    cout << '\n';
    return 0;
}
""",
            "analysis": "S 是 20，S->next 原本是 30。第一步 T->next=S->next 让 99 接住 30；"
                        "第二步 S->next=T 把 20 接到 99。输出 10 20 99 30。",
            "key": "后插两句：先 T->next=S->next，再 S->next=T。",
        },
        {
            "id": "LLE3", "title": "尾结点 rear 后接新结点（考试样卷选择第 10 题）",
            "prompt": "rear 指向当前尾结点，把新结点 p 链入表尾并让 p 成为新的表尾，输出整表。",
            "idea": "原题正确选项是 `rear->next = p; rear = p;`。"
                    "第一句把 p 接到尾后，第二句把 rear 移到 p；两句顺序不能反。",
            "code": r"""#include <iostream>
using namespace std;
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
int main() {
    Node head(0);
    Node* rear = &head;
    for (int v : {10, 20, 30}) {
        Node* p = new Node(v);
        rear->next = p;
        rear = p;
    }
    for (Node* p = head.next; p; p = p->next) {
        cout << p->data;
        if (p->next) cout << " ";
    }
    cout << '\n';
    return 0;
}
""",
            "analysis": "每次 rear 都指向最后一个结点：rear->next=p 接新结点，rear=p 更新表尾。"
                        "输出 10 20 30，且循环结束后 rear 指向 30。",
            "key": "尾插两步：rear->next=p; rear=p; 不要写成 rear->next=p->next。",
        },
        {
            "id": "LLE4", "title": "循环链表判尾与遍历（2014-2015-2 选择第 5 题）",
            "prompt": "带头结点的循环单链表，head 指向头结点，P 指向某结点：写出 P 为尾结点的条件，"
                      "并建表 10 20 30 后遍历一周输出。",
            "idea": "原题正确选项是 C：P->next == head。循环链表没有 next 为 nullptr 的结点，"
                    "尾结点的 next 指回头结点；遍历终止条件是 p != head。",
            "code": r"""#include <iostream>
using namespace std;
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
int main() {
    Node head(0);
    head.next = &head;
    Node* rear = &head;
    for (int v : {10, 20, 30}) {
        Node* s = new Node(v);
        s->next = rear->next;
        rear->next = s;
        rear = s;
    }
    Node* P = head.next;
    while (P->next != &head) P = P->next;
    cout << "tail=" << P->data << " ";
    for (Node* p = head.next; p != &head; p = p->next) {
        cout << p->data;
        if (p->next != &head) cout << " ";
    }
    cout << '\n';
    return 0;
}
""",
            "analysis": "循环链表尾结点的 next 是 head，所以 P->next==head 时 P 停在 30；"
                        "遍历一周用 p != head 结束，输出 tail=30 10 20 30。",
            "key": "判尾 p->next==head；遍历 while (p != head)，别写 while (p)。",
        },
        {
            "id": "LLE5", "title": "删除指定值的结点（先绕后放）",
            "prompt": "带头结点链表 10 20 30，删除 data==20 的结点，输出剩余结点。",
            "idea": "prev 从 head 出发，循环条件先判 prev->next 非空再比较 data，"
                    "找到后 prev->next=del->next 绕过，再 delete del 释放。",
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
    for (Node* p = head.next; p; p = p->next) {
        cout << p->data;
        if (p->next) cout << " ";
    }
    cout << '\n';
    return 0;
}
""",
            "analysis": "prev 停在 10，prev->next 是 20；把 prev->next 改为 20 的 next（30），"
                        "再 delete 掉 20，剩 10 30。循环条件里的 prev->next && 防止空指针解引用。",
            "key": "删除先 prev->next=del->next，再 delete del；顺序反了丢后半表。",
        },
        {
            "id": "LLE6", "title": "稀疏矩阵三元组有序插入（2014-2015-2 编程第 3 题）",
            "prompt": "带头结点单链表，把 (0,3,7)、(0,1,5)、(2,2,6)、(1,0,9) 按先行后列升序插入，输出整表。",
            "idea": "原题要求三元组结点按行序再列序排列。插入时先找前驱："
                    "while (prev->next && (prev->next->r < R || (prev->next->r == R && prev->next->c < C))) prev=prev->next；"
                    "再用插入两步法接入。",
            "code": r"""#include <iostream>
using namespace std;
struct Node {
    int r, c, v;
    Node* next;
    Node(int R, int C, int V) : r(R), c(C), v(V), next(nullptr) {}
};
int main() {
    Node head(0, 0, 0);
    int data[4][3] = {{0,3,7}, {0,1,5}, {2,2,6}, {1,0,9}};
    for (int i = 0; i < 4; ++i) {
        Node* prev = &head;
        while (prev->next &&
               (prev->next->r < data[i][0] ||
                (prev->next->r == data[i][0] && prev->next->c < data[i][1])))
            prev = prev->next;
        Node* s = new Node(data[i][0], data[i][1], data[i][2]);
        s->next = prev->next;
        prev->next = s;
    }
    for (Node* p = head.next; p; p = p->next) {
        cout << p->r << " " << p->c << " " << p->v;
        if (p->next) cout << " | ";
    }
    cout << '\n';
    return 0;
}
""",
            "analysis": "插入顺序打乱也没关系：每插一个都从表头找前驱。最终按 (行,列) 升序为 "
                        "(0,1,5)、(0,3,7)、(1,0,9)、(2,2,6)。复合比较先比 r 再比 c，"
                        "只比 r 会让同行内的列序错乱。",
            "key": "有序插入 = 找前驱 + 插入两步法；复合关键字用 r<R || (r==R && c<C)。",
        },
    ],
    "quiz_note": (
        "闭卷 20 分钟，4 题 × 5 分。先默写「插入先接后断、删除先绕后放、判尾 p->next==head」，"
        "再动笔；卡壳处记入回执表，做对了但想不起来的也要记。这是讲义内练手，不是模拟卷。"
    ),
    "quiz": [
        {
            "id": "LLQ1", "points": "5", "prompt": "用头插法依次插入 1、2、3，写出遍历结果。",
            "code": r"""#include <iostream>
using namespace std;
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
int main() {
    Node head(0);
    for (int v : {1, 2, 3}) {
        Node* s = new Node(v);
        s->next = head.next;
        head.next = s;
    }
    for (Node* p = head.next; p; p = p->next) {
        cout << p->data;
        if (p->next) cout << " ";
    }
    cout << '\n';
    return 0;
}
""",
            "explanation": "头插把新结点放在最前：插 1 得 1，插 2 得 2 1，插 3 得 3 2 1。"
                           "先 s->next=head.next 再 head.next=s；顺序反了会丢链。",
        },
        {
            "id": "LLQ2", "points": "5", "prompt": "在链表 10 20 30 的 20 后插入 99，写出遍历结果。",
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
    Node* S = head.next->next;
    Node* T = new Node(99);
    T->next = S->next;
    S->next = T;
    for (Node* p = head.next; p; p = p->next) {
        cout << p->data;
        if (p->next) cout << " ";
    }
    cout << '\n';
    return 0;
}
""",
            "explanation": "先接后断：99 接住 30，20 再接 99，输出 10 20 99 30。"
                           "若先写 S->next=T，30 的地址就丢了。",
        },
        {
            "id": "LLQ3", "points": "5", "prompt": "循环链表 head->10->20->head，写出尾结点的 data 与遍历一周的结果。",
            "code": r"""#include <iostream>
using namespace std;
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
int main() {
    Node head(0);
    head.next = &head;
    Node* a = new Node(10);
    Node* b = new Node(20);
    a->next = b;
    b->next = &head;
    head.next = a;
    Node* P = head.next;
    while (P->next != &head) P = P->next;
    cout << P->data << " ";
    for (Node* p = head.next; p != &head; p = p->next) {
        cout << p->data;
        if (p->next != &head) cout << " ";
    }
    cout << '\n';
    return 0;
}
""",
            "explanation": "尾结点满足 P->next==head，所以 P 停在 20；遍历一周从 head.next 开始，"
                           "到 p==head 停止，输出 20 10 20。写 while(p) 会死循环。",
        },
        {
            "id": "LLQ4", "points": "5", "prompt": "带头结点链表 10 20 30，删除表尾 30，写出剩余结点。",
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
    while (prev->next && prev->next->data != 30) prev = prev->next;
    if (prev->next) {
        Node* del = prev->next;
        prev->next = del->next;
        delete del;
    }
    for (Node* p = head.next; p; p = p->next) {
        cout << p->data;
        if (p->next) cout << " ";
    }
    cout << '\n';
    return 0;
}
""",
            "explanation": "prev 走到 20，prev->next 是尾结点 30；绕过它（prev->next=nullptr）再 delete，"
                           "输出 10 20。循环条件里的 prev->next && 保证不会解引用空指针。",
        },
    ],
    "errors": [
        "插入时先写 pos->next=s 再写 s->next=pos->next，后半条链丢失。",
        "删除时只改 prev->next 忘了 delete，造成内存泄漏；或先 delete 再改指针，访问已释放内存。",
        "循环链表判尾写成 p->next==nullptr（正确是 p->next==head）。",
        "循环链表遍历写 while(p)，没有终止条件，死循环；应写 while(p != head)。",
        "普通链表遍历写 while(p->next)，最后一个结点不进循环体。",
        "尾插时 rear->next=p 之后忘了 rear=p，下一个结点覆盖前一个。",
        "找前驱的循环里先写 prev->next->data 再判 prev->next，删表尾时空指针解引用。",
        "有序插入的复合比较只比行号不比列号，同一行内列序乱掉（2014 编程题的坑）。",
        "把 p->m 写成 p.m，或对象误用 ->；p->m 等价 (*p).m。",
        "忘记头结点：有头结点时插入删除从 head 找前驱，遍历从 head.next 开始，别把头结点当有效数据输出。",
    ],
    "cheatsheet": [
        ("成员访问", "p->m 等价 (*p).m；指针用 ->，对象用 .。"),
        ("后插", "先 s->next=pos->next，再 pos->next=s。"),
        ("尾插", "rear->next=p; rear=p; 两句顺序固定。"),
        ("头插", "s->next=head.next; head.next=s; 结果逆序。"),
        ("删除", "prev->next=del->next; delete del; 先绕后放。"),
        ("遍历", "while(p) 不写 while(p->next)，否则漏最后一个。"),
        ("循环判尾", "p->next==head，不是 nullptr。"),
        ("循环遍历", "while(p != head)，写 while(p) 会死循环。"),
        ("有序插入", "先找前驱，再接新结点；复合键 r<R || (r==R && c<C)。"),
        ("头结点", "插入删除从 head 找前驱，遍历从 head.next 开始。"),
    ],
    "global_cheat": [
        ("CP-08", "结构体 / 链表", "插入先接后断、删除先绕后放；循环判尾 p->next==head。"),
    ],
}
