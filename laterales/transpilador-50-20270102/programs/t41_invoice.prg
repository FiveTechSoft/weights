FUNCTION Main()
   LOCAL qty := {2, 3, 1}, price := {10, 25, 40}, i, total := 0
   FOR i := 1 TO Len(qty)
      total += qty[i] * price[i]
   NEXT
   ? total, total * 21 / 100
RETURN NIL
