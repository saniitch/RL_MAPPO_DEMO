

import numpy as np


def pickDirection(z):
  """
  select the basic direction and get value L for each direction
  :param z: current node
  :return: allDiection <dict>, L<float>
  """
  # 3D空间中 8+8+8+2=26个方向
  roadDist = [np.sqrt(2), np.sqrt(3), 0, 1]
  allDirection = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1],
                  [1, 1, 0], [1, 0, 1], [0, 1, 1], [-1, -1, 0], [-1, 0, -1], [0, -1, -1],
                  [1, -1, 0], [-1, 1, 0], [1, 0, -1], [-1, 0, 1], [0, 1, -1], [0, -1, 1],
                  [1, 1, 1], [-1, -1, -1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]
                  ]
  # fix values for each direction
  L = 3
  Ndirect = {}

  for pos in allDirection:
    pos = [pos[i] + list(z)[i] for i in range(3)]
    Ndirect[tuple(pos)] = L
  return Ndirect, L

if __name__ == '__main__':
  Ndirect, L = pickDirection(tuple([2.0, 2.0, 16.0]))
  for xvector in Ndirect:
    print(xvector,'\t',Ndirect[xvector])
  print(max(Ndirect,key=lambda x:Ndirect[x]))
