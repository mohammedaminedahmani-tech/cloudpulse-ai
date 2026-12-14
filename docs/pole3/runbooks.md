# Fiches de remédiation (exemples génériques à valider)

## Saturation de capacité
Mots-clés : saturation, cpu, mémoire, charge, serveurs manquants, autoscaling
1. Vérifier l'utilisation CPU et mémoire de la fenêtre.
2. Ajouter au moins le nombre de serveurs manquants.
3. Surveiller les deux fenêtres suivantes avant de réduire la capacité.

## Erreur de bloc HDFS
Mots-clés : hdfs block blk datanode namenode PacketResponder receiving received replicate delete exception addStoredBlock allocateBlock
1. Identifier le bloc et le DataNode concernés.
2. Contrôler l'intégrité avec `hdfs fsck`.
3. Vérifier la réplication et l'état du DataNode.
4. Isoler le DataNode si les erreurs se répètent.

## Panne matérielle ou noyau
Mots-clés : kernel fatal ras machine check interrupt memory parity cache tlb ecc instruction panic
1. Isoler le nœud et déplacer ses tâches.
2. Consulter les journaux matériels.
3. Lancer un diagnostic mémoire et processeur.
4. Remettre le nœud en service seulement après validation.

## Panne de stockage ou de réseau
Mots-clés : network socket connection timeout link torus ciod lustre filesystem mount io error stream
1. Vérifier la connectivité entre les nœuds.
2. Contrôler les montages et l'espace disque.
3. Redémarrer le service concerné et surveiller les erreurs.
