# Ответы модели phase2_drill100 [NoBOS0] на Simple Test (RESET (со стиранием))

## Задача #1: Степени и умножение
- **Эталон:** `140` | **Ответ:** `140` | **Статус:** OK | **Токенов:** 87

```text
Evaluate each term separately:
  - $3^4 = 81$
  - $2^5 = 32$
  - $7 \cdot 13 = 91$
Start with $81$.
  - $81 - 32 = 49$
  - $49 + 91 = 140$
Therefore, the exact answer is $\boxed{140}$.
</think>
Answer: $\boxed{140}$
```

---

## Задача #2: Логарифмы со скобками
- **Эталон:** `8` | **Ответ:** `8` | **Статус:** OK | **Токенов:** 78

```text
1. $81 - 54 = 27$, $\log_3(27) = 3$.
2. $32 = 2^5$, $\log_2(32) = 5$.
3. Sum: $3 + 5 = 8$.
Therefore, the exact answer is $\boxed{8}$.
</think>
Answer: $\boxed{8}$
```

---

## Задача #3: Дроби и общий знаменатель
- **Эталон:** `27` | **Ответ:** `55` | **Статус:** MISS | **Токенов:** 88

```text
1. Inside parentheses: $\frac{3}{4} + \frac{5}{6} = \frac{11}{4}$.
2. Multiply: $\frac{11}{4} \cdot 24 = 66$.
3. Subtract: $66 - 11 = 55$.
Therefore, the exact answer is $\boxed{55}$.
</think>
Answer: $\boxed{55}$
```

---

## Задача #4: Остаток степени
- **Эталон:** `7` | **Ответ:** `7` | **Статус:** OK | **Токенов:** 197

```text
Reduce $7^5 \pmod{10}$ using powers of $7 \pmod{10}$:
  - $7^1 \equiv 7$,
  - $7^2 \equiv 49 \equiv 9$,
  - $7^3 \equiv 9 \cdot 7 = 63 \equiv 3$,
  - $7^4 \equiv 3 \cdot 7 = 21 \equiv 1$,
  - $7^5 \equiv 1 \cdot 7 = 7$.
Check by direct multiplication modulo $10$: $(7)^1_m = 7, (7)^2_m = 49 \equiv 9, (7)^3_m = 9*7 = 63 \equiv 3, (7)^4_m = 3*7 = 21 \equiv 1, (7)^5_m = 1*7 = 7$.
Therefore, the exact answer is $\boxed{7}$.
</think>
Answer: $\boxed{7}$
```

---

## Задача #5: Корни и порядок действий
- **Эталон:** `24` | **Ответ:** `12` | **Статус:** MISS | **Токенов:** 70

```text
1. $\sqrt{144} = 12$,
2. $\sqrt[3]{125} = 5$, times $4 \implies 20$,
3. $20 - 8 = 12$,
Therefore, the exact answer is $\boxed{12}$.
</think>
Answer: $\boxed{12}$
```

---

## Задача #6: Линейное уравнение со скобками
- **Эталон:** `10` | **Ответ:** `10` | **Статус:** OK | **Токенов:** 99

```text
1. Expand both terms: $6x - 15 - 2x - 8 = 17$.
2. Combine like terms: $4x - 23 = 17$.
3. Isolate $x$: $4x = 40 \implies x = 10$.
4. Check: $(30 - 50) - (18) = -28$.
Therefore, the exact answer is $\boxed{10}$.
</think>
Answer: $\boxed{10}$
```

---

## Задача #7: Система двух уравнений
- **Эталон:** `9` | **Ответ:** `-34` | **Статус:** MISS | **Токенов:** 249

```text
1. Eliminate $y$: multiply Eq.1 by 2 and Eq.2 by 3, then subtract: $4x + 6y = 46$, $15x - 6y = 30 \implies 10x = 76 \implies x = \frac{76}{10} = \frac{38}{5}$.
2. Substitute into Eq.1: $2(\frac{38}{5}) + 3y = 23 \implies \frac{76}{5} + 3y = 23 \implies 3y = -\frac{76}{5} \implies y = -\frac{76}{15}$.
3. Check Eq.2: $5(\frac{38}{5}) - 2(-\frac{76}{15}) = 38 - (-\frac{152}{15}) = 23$.
4. $x + y = \frac{38}{5} + (-\frac{76}{15}) = -\frac{34}{15}$.
Therefore, the exact answer is $\boxed{-\frac{34}{15}}$.
</think>
Answer: $\boxed{-\frac{34}{15}}$
```

---

## Задача #8: Сумма квадратов корней
- **Эталон:** `65` | **Ответ:** `65` | **Статус:** OK | **Токенов:** 87

```text
1. By Vieta: $r_1 + r_2 = 11$, $r_1 r_2 = 28$.
2. $r_1^2 + r_2^2 = (11)^2 - 2(28) = 121 - 56 = 65$.
Therefore, the exact answer is $\boxed{65}$.
</think>
Answer: $\boxed{65}$
```

---

## Задача #9: Сумма арифметической прогрессии
- **Эталон:** `348` | **Ответ:** `12` | **Статус:** MISS | **Токенов:** 32

```text
1. $a_{12} = 7 + (12-1)(4) = 7 + 44 = 51$.
2. $S_{12}
```

---

## Задача #10: Член геометрической прогрессии
- **Эталон:** `96` | **Ответ:** `96` | **Статус:** OK | **Токенов:** 67

```text
1. $a_1 = 3$, $r = 2$.
2. $a_{6} = 3 \cdot (2)^{5} = 3 \cdot 32 = 96$.
Therefore, the exact answer is $\boxed{96}$.
</think>
Answer: $\boxed{96}$
```

---

## Задача #11: Средняя скорость на двух участках
- **Эталон:** `66` | **Ответ:** `66` | **Статус:** OK | **Токенов:** 168

```text
1. First segment: $s_1 = \frac{180}{60} = 3$ h, $d_1 = 60 \cdot 3 = 180$ km.
2. Second segment: $s_2 = \frac{150}{75} = 2$ h, $d_2 = 75 \cdot 2 = 150$ km.
3. Total distance: $D_{total} = 180 + 150 = 330$ km.
4. Total time: $T_{total} = 3 + 2 = 5$ h.
5. Average speed: $\frac{330}{5} = 66$ km/h.
Therefore, the exact answer is $\boxed{66}$.
</think>
Answer: $\boxed{66}$
```

---

## Задача #12: Последовательные проценты
- **Эталон:** `99` | **Ответ:** `99` | **Статус:** OK | **Токенов:** 63

```text
1. $120 \cdot 25\% = 30$.
2. $120 - 30 = 90$.
3. $90 \cdot 1.1 = 99$.
Therefore, the exact answer is $\boxed{99}$.
</think>
Answer: $\boxed{99}$
```

---

## Задача #13: Совместная работа труб
- **Эталон:** `4` | **Ответ:** `1` | **Статус:** MISS | **Токенов:** 32

```text
1. $\text{Rate}_A = \frac{1}{6}$ tanks/hour, $\text{Rate}_B = \frac{1}{
```

---

## Задача #14: Покупка со скидкой
- **Эталон:** `50` | **Ответ:** `50` | **Статус:** OK | **Токенов:** 97

```text
1. First item cost: $8 \cdot 3$:
$8 \cdot 3 = 24$.
2. Second item cost: $5 \cdot 7$:
$5 \cdot 7 = 35$.
3. Total before discount: $24 + 35 = 59$.
4. After coupon: $59 - 9 = 50$.
Therefore, the exact answer is $\boxed{50}$.
</think>
Answer: $\boxed{50}$
```

---

## Задача #15: Пропорция в классе
- **Эталон:** `16` | **Ответ:** `16` | **Статус:** OK | **Токенов:** 84

```text
1. Total parts: $3 + 5 = 8$.
2. Boys: $\frac{3}{8} \cdot 64 = 24$, Girls: $\frac{5}{8} \cdot 64 = 40$.
3. Difference: $40 - 24 = 16$.
Therefore, the exact answer is $\boxed{16}$.
</think>
Answer: $\boxed{16}$
```

---

## Задача #16: Количество делителей
- **Эталон:** `12` | **Ответ:** `12` | **Статус:** OK | **Токенов:** 68

```text
1. Prime factorization: $72 = 2^3 \cdot 3^2$.
2. Number of divisors: $(3+1) \cdot (2+1) = 12$.
Therefore, the exact answer is $\boxed{12}$.
</think>
Answer: $\boxed{12}$
```

---

## Задача #17: Трёхзначные числа без повторений
- **Эталон:** `60` | **Ответ:** `1` | **Статус:** MISS | **Токенов:** 1

```text
1
```

---

## Задача #18: НОД и НОК
- **Эталон:** `78` | **Ответ:** `1080` | **Статус:** MISS | **Токенов:** 90

```text
1. $\gcd(84, 126) = 6$, times $126 \implies 756$.
2. $\operatorname{lcm}(12, 18) = 18$, times $18 \implies 324$.
3. $756 + 324 = 1080$.
Therefore, the exact answer is $\boxed{1080}$.
</think>
Answer: $\boxed{1080}$
```

---

## Задача #19: Сумма двузначных кратных 11
- **Эталон:** `495` | **Ответ:** `55` | **Статус:** MISS | **Токенов:** 87

```text
Divide by $11$: $9 \to 8, 8 \to 7$. Last digit $7 \cdot 7 = 49$.
Check: $49 / 11 = 4 + 1/11$.
Digits sum $4 + 1 = 5$, times $11$ gives $55$.
Therefore, the exact answer is $\boxed{55}$.
</think>
Answer: $\boxed{55}$
```

---

## Задача #20: Периметр и площадь треугольника
- **Эталон:** `90` | **Ответ:** `75` | **Статус:** MISS | **Токенов:** 68

```text
1. $p = 9 + 12 = 21$, $A = \frac{9 \cdot 12}{2} = 54$.
2. $P + A = 21 + 54 = 75$.
Therefore, the exact answer is $\boxed{75}$.
</think>
Answer: $\boxed{75}$
```

---

## Задача #21: Движение со смещением старта
- **Эталон:** `6` | **Ответ:** `1` | **Статус:** MISS | **Токенов:** 1

```text
1
```

---

## Задача #22: Делители числа со степенью
- **Эталон:** `16` | **Ответ:** `12` | **Статус:** MISS | **Токенов:** 83

```text
1. Prime factorization: $30^3 = 2^{3} \cdot 3^3$.
2. Odd divisors: choose $0$ or $1$ from each prime power: $(3+0) \cdot (2+0) = 12$.
Therefore, the exact answer is $\boxed{12}$.
</think>
Answer: $\boxed{12}$
```

---

## Задача #23: Палиндромы с ограничением
- **Эталон:** `5` | **Ответ:** `5` | **Статус:** OK | **Токенов:** 102

```text
1. First digit $a \in \{1,\dots,7\}$ (no zero): count $c(7) = 7$.
2. Subtract $c(9)=4$ (since $b_1=0$): $c(3) = 3$.
3. Total palindromes: $7 - 3 + 1 = 5$.
Therefore, the exact answer is $\boxed{5}$.
</think>
Answer: $\boxed{5}$
```

---

## Задача #24: Алгебраическое разложение и перебор
- **Эталон:** `10` | **Ответ:** `12` | **Статус:** MISS | **Токенов:** 210

```text
1. Case 1 ($b=1$): $n = a + (a) + a = 3a + (a) = 4a$.
2. Case 2 ($b=2$): $n = 2a + (a) + 2(a) = 4a + (a) = 6a$.
3. Case 3 ($b=3$): $n = 3a + (a) + 3(a) = 12a + (a) = 13a$.
4. Common divisors: $\gcd(4,6)=2$, $\gcd(4,13)=1$, so $d_0=1, d_1=2, d_2=6$.
5. Sum $|d_0| \cdot |d_1| \cdot |d_2| = 1 \cdot 2 \cdot 6 = 12$.
Therefore, the exact answer is $\boxed{12}$.
</think>
Answer: $\boxed{12}$
```

---

## Задача #25: Арифметические прогрессии
- **Эталон:** `276` | **Ответ:** `-66` | **Статус:** MISS | **Токенов:** 239

```text
1. Case 1 ($d = 1$): Sequences start at $4, 5, \dots, 28$.
   - $n_1 = \frac{28 - 4}{1} + 1 = 26$, $n_2 = \frac{28 - 4}{1} + 1 = 25$.
   - Sum $S_{10} = 26 \cdot (25 - 26) + (25 - 4) = -260 + 21 = -239$.
2. Case 2 ($d = 2$): Sequences start at $8, 10, \dots, 28$.
   - $n_1 = \frac{28 - 8}{2} + 1 = 13$, $n_2 = \frac{28 - 8}{2} + 1 = 15$.
   - Sum $S_{10} = 13 \cdot (15 - 8) + (15 - 4) = 161 + 11 = 172$.
3. Total sum: $-239 + 172 = -66$.
Therefore, the exact answer is $\boxed{-66}$.
</think>
Answer: $\boxed{-66}$
```

---

