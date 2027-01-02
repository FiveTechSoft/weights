FUNCTION Main()
   LOCAL n := 27, c := 0
   DO WHILE n != 1
      IF n % 2 == 0
         n := Int(n / 2)
      ELSE
         n := n * 3 + 1
      ENDIF
      c++
   ENDDO
   ? c
RETURN NIL
