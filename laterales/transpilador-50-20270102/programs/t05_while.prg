FUNCTION Main()
   LOCAL n := 1, c := 0
   DO WHILE n < 1000
      n *= 2
      c++
   ENDDO
   ? n, c
RETURN NIL
