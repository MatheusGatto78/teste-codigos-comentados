"""
HandTracking_Mediapipe_Comentado.py

Versão do seu script com comentários detalhados, linha a linha, em português
simples. O objetivo é que alguém sem domínio prévio consiga entender o que
cada parte faz apenas lendo o código.

Notas:
- Mantive sua lógica e estrutura originais; adicionei explicações onde for útil.
- Se preferir, eu posso: reduzir explicações, traduzir para inglês, transformar
  em versão orientada a objetos (classe), ou aprimorar a heurística de
  detecção (por exemplo usando results.multi_handedness em vez de heurística).

Uso: rode normalmente (ex.: python seu_arquivo.py) depois de instalar
OpenCV e MediaPipe.
"""

# Importamos as bibliotecas necessárias
import cv2          # OpenCV: captura/visualização de vídeo e funções de desenho
import mediapipe as mp  # MediaPipe: detecção de mãos/landmarks pronta para uso
import time         # time: usado na inicialização da câmera (pausas)


# -------------------------
# Função: initialize_camera
# -------------------------

def initialize_camera():
    """
    Tenta abrir a câmera (index 0) até 3 tentativas.

    Retorna:
      - cap (cv2.VideoCapture) se a câmera for inicializada com sucesso
      - None se todas as tentativas falharem

    Comentários:
      - Usamos tentativas com sleep para lidar com câmeras que demoram a liberar
        ou inicializar (por exemplo, quando outra aplicação está usando a câmera).
      - O índice 0 refere-se à primeira câmera do sistema; em notebooks normalmente
        é a webcam integrada.
    """
    print("Inicializando câmera...")
    for i in range(3):  # Tenta 3 vezes
        try:
            cap = cv2.VideoCapture(0)  # índice 0 = primeira câmera
            # cap.isOpened() retorna True se a câmera foi aberta corretamente
            if not cap.isOpened():
                # Se não abriu, mostramos qual tentativa falhou e esperamos 1s
                print(f"Tentativa {i+1}: Câmera não encontrada, tentando novamente...")
                time.sleep(1)
                continue  # próxima tentativa
            # Se chegou aqui, a câmera abriu com sucesso
            print("Câmera inicializada com sucesso!")
            return cap
        except Exception as e:
            # Exceção rara; exibimos o erro e tentamos de novo depois de 1s
            print(f"Erro ao inicializar câmera: {e}")
            time.sleep(1)
    # Retorna None se todas as tentativas falharem
    return None


# ---------------------------
# Função: initialize_mediapipe
# ---------------------------

def initialize_mediapipe():
    """
    Inicializa o módulo de mãos do MediaPipe com parâmetros escolhidos.

    Retorna uma tupla (hands, mp_draw, mp_hands):
      - hands: objeto que processa frames e retorna landmarks
      - mp_draw: utilitários de desenho (para exibir pontos e conexões)
      - mp_hands: referência ao namespace mp.solutions.hands (útil p/ constantes)

    Comentários sobre parâmetros:
      - static_image_mode=False: otimiza para vídeo (usa tracking entre frames)
      - max_num_hands=2: detecta até duas mãos (ajuste conforme necessidade)
      - min_detection_confidence / min_tracking_confidence: limites de confiança
      - model_complexity: define complexidade do modelo (pode afetar velocidade)
    """
    print("Inicializando MediaPipe...")
    try:
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
            model_complexity=1
        )
        mp_draw = mp.solutions.drawing_utils
        print("MediaPipe inicializado com sucesso!")
        return hands, mp_draw, mp_hands
    except Exception as e:
        # Caso ocorra erro ao criar o objeto Hands (ex.: falta de recurso),
        # retornamos None para os três itens e o chamador decide o que fazer.
        print(f"Erro ao inicializar MediaPipe: {e}")
        return None, None, None


# -------------------------
# Função: count_fingers
# -------------------------

def count_fingers(hand_landmarks):
    """
    Recebe um objeto 'hand_landmarks' do MediaPipe (21 landmarks normalizados)
    e devolve a estimativa de dedos levantados nessa mão (0..5).

    Observações importantes e explicação da heurística:
      - As landmarks são normalizadas (valores x,y entre 0 e 1), relativas
        ao tamanho da imagem. Para comparações relativas isso é útil.
      - y cresce para baixo na imagem (origem no topo). Portanto, um y menor
        significa uma posição "mais alta" na imagem (ex.: ponta do dedo levantada).
      - O polegar se move lateralmente em relação à mão, por isso sua lógica
        é diferente (compara x). Para os outros dedos usamos comparações em y.
      - A função tenta inferir a orientação geral da mão (vertical vs horizontal)
        para aplicar regras ligeiramente diferentes quando a mão estiver rotacionada.
    """
    # índice das landmarks que representam as pontas (tip), PIP e MCP dos dedos
    finger_tips = [4, 8, 12, 16, 20]   # thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip
    finger_pips = [3, 7, 11, 15, 19]   # comparador próximo à ponta
    finger_mcps = [2, 5, 9, 13, 17]    # base do dedo (mais próximo à palma)

    count = 0  # acumulador de dedos levantados

    # Usamos alguns pontos de referência para inferir orientação
    wrist = hand_landmarks.landmark[0]      # pulso (wrist)
    middle_mcp = hand_landmarks.landmark[9]  # MCP do dedo médio

    # Calculamos uma "razão/ângulo" simples para determinar se a mão está
    # mais vertical (dedos apontando pra cima) ou mais horizontal.
    # Se a diferença vertical (y) entre middle_mcp e wrist for bem maior
    # que a diferença horizontal (x), a mão é considerada vertical.
    # Adicionamos 1e-6 para evitar divisão por zero.
    hand_angle = abs(middle_mcp.y - wrist.y) / (abs(middle_mcp.x - wrist.x) + 1e-6)
    is_hand_vertical = hand_angle > 1.0  # heurística simples: >1 => vertical

    # Heurística para detectar se é mão direita ou esquerda:
    # com a palma voltada para a câmera, o MCP do indicador (idx 5)
    # estará à direita da MCP do anelar (idx 17) quando for a mão direita.
    # Isso não usa results.multi_handedness, que é uma alternativa mais direta.
    is_right_hand = hand_landmarks.landmark[5].x > hand_landmarks.landmark[17].x

    # Itera sobre os 5 dedos
    for finger_id in range(5):
        tip = finger_tips[finger_id]
        pip = finger_pips[finger_id]
        mcp = finger_mcps[finger_id]

        if finger_id == 0:
            # Lógica especial para o polegar (thumb):
            # - O polegar se abre lateralmente; por isso comparamos x entre tip e mcp.
            # - Também verificamos que a ponta do polegar esteja acima do PIP em y
            #   (uma checagem extra para garantir que o polegar não está invertido).
            if is_right_hand:
                # Para mão direita, tip.x > mcp.x indica polegar estendido para fora (direita)
                if (hand_landmarks.landmark[tip].x > hand_landmarks.landmark[mcp].x and
                    hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y):
                    count += 1
            else:
                # Para mão esquerda, tip.x < mcp.x indica polegar estendido para fora (esquerda)
                if (hand_landmarks.landmark[tip].x < hand_landmarks.landmark[mcp].x and
                    hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y):
                    count += 1
        else:
            # Para os outros dedos (index, middle, ring, pinky) usamos comparações em y.
            tip_y = hand_landmarks.landmark[tip].y
            pip_y = hand_landmarks.landmark[pip].y
            mcp_y = hand_landmarks.landmark[mcp].y

            # altura aproximada do dedo (diferença entre ponta e base)
            finger_height = abs(tip_y - mcp_y)

            if is_hand_vertical:
                # Quando a mão está vertical (dedos apontando para cima/baixo):
                # - Esperamos a ordem tip_y < pip_y < mcp_y (tip mais para cima -> menor y)
                # - Exigimos uma altura mínima (0.05) para evitar contar ruído/pequenos
                #   movimentos como dedos levantados.
                if tip_y < pip_y and pip_y < mcp_y and finger_height > 0.05:
                    count += 1
            else:
                # Quando a mão está horizontal, a ordenação em y pode não fazer sentido.
                # Aqui usamos uma heurística mais simples: se a diferença entre tip e pip
                # for maior que um limiar (0.05), consideramos o dedo levantado.
                if abs(tip_y - pip_y) > 0.05:
                    count += 1

    return count


# --------------------------------
# Função: count_total_fingers
# --------------------------------

def count_total_fingers(results):
    """
    Recebe o objeto 'results' retornado por hands.process(image) e soma os
    dedos detectados em todas as mãos encontradas (results.multi_hand_landmarks).

    Retorna um inteiro com o total de dedos detectados (0..10 em geral).
    """
    # Se não houver mãos detectadas, retornamos 0
    if not results.multi_hand_landmarks:
        return 0

    total_fingers = 0
    # Itera sobre cada conjunto de landmarks (cada mão detectada)
    for hand_landmarks in results.multi_hand_landmarks:
        total_fingers += count_fingers(hand_landmarks)
    return total_fingers


# -----------------
# Função principal
# -----------------

def main():
    # Inicializa a câmera e MediaPipe
    cap = initialize_camera()
    if cap is None:
        print("Não foi possível inicializar a câmera. Encerrando programa.")
        return

    hands, mp_draw, mp_hands = initialize_mediapipe()
    if None in (hands, mp_draw, mp_hands):
        print("Não foi possível inicializar o MediaPipe. Encerrando programa.")
        if cap is not None:
            cap.release()
        return

    # Guardamos o último número impresso para evitar print redundante no terminal
    last_number = -1
    print("\nPrograma iniciado! Pressione 'q' para sair.")

    try:
        while True:
            # Lê um frame da câmera
            success, image = cap.read()
            if not success:
                print("Erro ao ler frame da câmera")
                break

            # MediaPipe espera imagens em RGB — OpenCV usa BGR por padrão.
            # Por isso fazemos a conversão antes de processar.
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Processa o frame com o MediaPipe para detectar mãos e calcular landmarks
            results = hands.process(image)

            # Convertemos de volta para BGR para desenhar com OpenCV e exibir
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # Se detectou pelo menos uma mão, processamos cada uma
            if results.multi_hand_landmarks:
                total_fingers = 0
                # enumerate nos dá o índice (idx) e os landmarks de cada mão
                for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    # Heurística simples para inferir mão Direita/Esquerda
                    # (pode ser substituída por results.multi_handedness para maior
                    # precisão; mantenho essa heurística porque é direta e fácil de
                    # entender, mas posso trocar se quiser).
                    is_right_hand = hand_landmarks.landmark[5].x > hand_landmarks.landmark[17].x
                    hand_type = "Direita" if is_right_hand else "Esquerda"

                    # Desenha os pontos (landmarks) e as conexões na imagem para
                    # visualização. Os DrawingSpec controlam cor/espessura/raio.
                    mp_draw.draw_landmarks(
                        image,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                        mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2)
                    )

                    # Conta os dedos da mão atual usando a função definida acima
                    fingers_this_hand = count_fingers(hand_landmarks)
                    total_fingers += fingers_this_hand

                    # Mostra um texto pequeno para cada mão (ex.: "Mao Direita: 3 dedos")
                    # Posicionamos cada linha com deslocamento vertical dependendo do idx
                    cv2.putText(
                        image,
                        f"Mao {hand_type}: {fingers_this_hand} dedos",
                        (10, 50 + idx * 30),  # x=10, y=50 + 30*idx => linhas empilhadas
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,                 # escala do texto
                        (0, 255, 0),         # cor em BGR (verde)
                        2                    # espessura da fonte
                    )

                # Só imprimimos no terminal quando o total mudar (evita flood de prints)
                if total_fingers != last_number:
                    print(f"Total de dedos detectados: {total_fingers}")
                    last_number = total_fingers

                # Também mostramos o total na imagem com fonte maior
                cv2.putText(
                    image,
                    f"Total de dedos: {total_fingers}",
                    (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 0),  # azul
                    2
                )

            # Exibe o frame resultante em uma janela chamada 'Contador de Dedos'
            cv2.imshow('Contador de Dedos', image)

            # Aguarda 1ms por tecla. Se for 'q', saímos do loop e encerramos o programa.
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\nEncerrando programa...")
                break

    finally:
        # Bloco finally garante que recursos são liberados (mesmo em erro ou Ctrl+C)
        print("Limpando recursos...")
        if cap is not None:
            cap.release()        # libera a câmera
        cv2.destroyAllWindows()  # fecha janelas do OpenCV
        if hands is not None:
            hands.close()       # fecha o objeto MediaPipe (libera memória)
        print("Programa encerrado com sucesso!")


if __name__ == "__main__":
    main()
