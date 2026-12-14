# Base de connaissances (fiches rédigées pour le projet, à valider)

## Saturation de capacité
Famille : capacite
Saturation CPU ou mémoire, charge supérieure à la capacité, serveurs manquants, autoscaling.
1. Vérifier l'utilisation CPU et mémoire de la fenêtre.
2. Ajouter au moins le nombre de serveurs manquants.
3. Surveiller les deux fenêtres suivantes avant de réduire la capacité.

## HDFS : réplication de bloc anormale
Famille : hdfs
Demande addStoredBlock redondante, blockMap, bloc sur-répliqué ou sous-répliqué, ask to replicate, transfert de bloc entre DataNodes.
1. Identifier le bloc et les DataNodes qui le détiennent avec `hdfs fsck / -blocks -locations`.
2. Vérifier le facteur de réplication du fichier.
3. Contrôler l'état des DataNodes avec `hdfs dfsadmin -report`.

## HDFS : échec de suppression de bloc
Famille : hdfs
Unexpected error trying to delete block, BlockInfo not found, Deleting block file, invalidSet, métadonnées incohérentes entre NameNode et DataNode.
1. Chercher le bloc dans les journaux du NameNode et du DataNode.
2. Vérifier la cohérence avec `hdfs fsck`.
3. Contrôler l'état du disque du DataNode avant tout redémarrage.

## HDFS : échec d'écriture ou de lecture de bloc
Famille : hdfs
Exception in receiveBlock, writeBlock, PacketResponder interrupted, got exception while serving, erreur pendant la réception d'un bloc.
1. Identifier le DataNode source et le DataNode destination.
2. Vérifier la connectivité réseau et l'espace disque des deux nœuds.
3. Isoler le DataNode si les erreurs se répètent.

## Matériel : carte de liaison et interconnexion
Famille : materiel
RAS LINKCARD FATAL, MidplaneSwitchController, iap failed, liaison entre midplanes.
1. Relever l'emplacement de la carte dans le message.
2. Drainer les tâches du midplane concerné.
3. Faire contrôler puis remplacer la carte de liaison si l'erreur persiste.

## Matériel : alimentation
Famille : materiel
Power deactivated, module désactivé, panne d'alimentation d'un midplane ou d'une carte de nœuds.
1. Vérifier l'alimentation du module indiqué.
2. Déplacer les tâches vers d'autres nœuds.
3. Remettre le module en service seulement après validation.

## Matériel : mémoire et processeur
Famille : materiel
RAS KERNEL FATAL machine check, memory parity, ECC, cache, TLB, instruction, kernel panic.
1. Isoler le nœud.
2. Consulter les journaux matériels.
3. Lancer un diagnostic mémoire et processeur.

## Réseau : communication de contrôle rompue
Famille : reseau
Socket closed, connection timeout, MailboxMonitor, lib_ido_error, torus, ciod, liaison de contrôle perdue.
1. Vérifier la connectivité entre le nœud de service et les nœuds de calcul.
2. Redémarrer le service de contrôle concerné.
3. Surveiller la réapparition de l'erreur.

## Stockage : système de fichiers
Famille : stockage
Lustre, mount failed, I/O error, filesystem, espace disque, lecture ou écriture impossible.
1. Contrôler les montages.
2. Vérifier l'espace et la santé des disques.
3. Remonter le système de fichiers après correction.
