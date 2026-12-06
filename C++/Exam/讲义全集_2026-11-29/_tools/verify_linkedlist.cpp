// 自动生成：所有例题与自检代码的输出复核，禁止手填输出。
#include <iostream>
#include <iostream>
using namespace std;

namespace LLE1 {
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
void run() {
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
}
}  // namespace LLE1

namespace LLE2 {
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
void run() {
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
}
}  // namespace LLE2

namespace LLE3 {
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
void run() {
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
}
}  // namespace LLE3

namespace LLE4 {
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
void run() {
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
}
}  // namespace LLE4

namespace LLE5 {
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
void run() {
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
}
}  // namespace LLE5

namespace LLE6 {
struct Node {
    int r, c, v;
    Node* next;
    Node(int R, int C, int V) : r(R), c(C), v(V), next(nullptr) {}
};
void run() {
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
}
}  // namespace LLE6

namespace LLQ1 {
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
void run() {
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
}
}  // namespace LLQ1

namespace LLQ2 {
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
void run() {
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
}
}  // namespace LLQ2

namespace LLQ3 {
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
void run() {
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
}
}  // namespace LLQ3

namespace LLQ4 {
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
void run() {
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
}
}  // namespace LLQ4

int main() {
    cout << "LLE1|";
    LLE1::run();
    cout << "<END>\n";
    cout << "LLE2|";
    LLE2::run();
    cout << "<END>\n";
    cout << "LLE3|";
    LLE3::run();
    cout << "<END>\n";
    cout << "LLE4|";
    LLE4::run();
    cout << "<END>\n";
    cout << "LLE5|";
    LLE5::run();
    cout << "<END>\n";
    cout << "LLE6|";
    LLE6::run();
    cout << "<END>\n";
    cout << "LLQ1|";
    LLQ1::run();
    cout << "<END>\n";
    cout << "LLQ2|";
    LLQ2::run();
    cout << "<END>\n";
    cout << "LLQ3|";
    LLQ3::run();
    cout << "<END>\n";
    cout << "LLQ4|";
    LLQ4::run();
    cout << "<END>\n";
    return 0;
}
