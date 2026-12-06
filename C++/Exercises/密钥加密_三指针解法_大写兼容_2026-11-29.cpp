#include <iostream>
using namespace std;

int main() {
    int t;
    cin >> t;
    while (t--) {
        char a[55], b[55], c[55];
        cin >> a >> b;
        char *p = a, *q = b, *s = c, *head = b;

        while (*p != '\0') {
            int y = *q - '0';
            if (*p >= 'a' && *p <= 'z') {
                int x = *p - 'a';
                *s = char('a' + (x + y) % 26);
            } else if (*p >= 'A' && *p <= 'Z') {
                int x = *p - 'A';
                *s = char('A' + (x + y) % 26);
            } else {
                *s = *p;
            }

            p++;
            q++;
            s++;
            if (*q == '\0') q = head;
        }

        *s = '\0';
        cout << c << endl;
    }
    return 0;
}
