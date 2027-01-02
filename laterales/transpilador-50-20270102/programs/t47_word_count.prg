FUNCTION Main()
   LOCAL s := "uno dos tres cuatro", i, c := 1
   FOR i := 1 TO Len(s)
      IF SubStr(s, i, 1) == " "
         c++
      ENDIF
   NEXT
   ? c
RETURN NIL
